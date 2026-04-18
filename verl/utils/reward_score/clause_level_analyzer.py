"""
EXPO-SQL Clause-Level Analyzer: Combined Rule-based (Stage 1) + Incremental Execution (Stage 2)

Stage 1 (Rule-based): Maps certain diff types directly to clauses (high precision).
Stage 2 (Incremental): Resolves uncertain diff types via clause-wise incremental execution.

Core logic:
1. Compute final diff between gold and predicted results.
2. Certain diff types (e.g., col_count_diff, row_order_diff) are mapped directly via rules.
3. Uncertain diff types (e.g., row_subset, row_disjoint) are narrowed down by incremental execution.
4. Incremental: compare previous step vs current step to locate the step-level diff.
5. A clause is identified as causal if its step diff matches the final diff type.
"""

import re
from typing import Dict, List, Tuple, Set, Optional, Any
from collections import OrderedDict

try:
    from .clause_extractor import normalize_clause_name
    from .clause_utils import (
        classify_diff_type,
        parse_sql_clauses,
        build_ablation_sqls,
        execute_sql,
        CLAUSE_DEPENDENCIES,
        normalize_column_names,
        has_iue,
        run_iue_ablation,
        compute_iue_segments,
    )
except ImportError:
    from clause_extractor import normalize_clause_name
    from clause_utils import (
        classify_diff_type,
        parse_sql_clauses,
        build_ablation_sqls,
        execute_sql,
        CLAUSE_DEPENDENCIES,
        normalize_column_names,
        has_iue,
        run_iue_ablation,
        compute_iue_segments,
    )


# =============================================================================
# Rule-based Mapping (Stage 1)
# =============================================================================

# Certain diff types that map to a single clause with high precision.
CERTAIN_MAPPING = {
    'col_count_diff': {'SELECT'},    # different column count -> SELECT
    'col_name_diff': {'SELECT'},     # different column names -> SELECT
    'row_dedup_diff': {'SELECT'},    # DISTINCT handling difference -> SELECT
    'row_order_diff': {'ORDER_BY'},  # ordering difference -> ORDER BY
}

# Uncertain diff types - candidate clauses to narrow down via incremental execution.
# SELECT: aggregate function changes (COUNT -> SUM, etc.) may affect row content.
# IUE: UNION/INTERSECT/EXCEPT may affect row differences.
UNCERTAIN_MAPPING = {
    'value_diff': {'SELECT', 'GROUP_BY'},
    'row_subset': {'SELECT', 'WHERE', 'HAVING', 'LIMIT', 'FROM', 'JOIN', 'GROUP_BY', 'IUE'},
    'row_superset': {'SELECT', 'WHERE', 'HAVING', 'LIMIT', 'FROM', 'JOIN', 'GROUP_BY', 'IUE'},
    'row_disjoint': {'SELECT', 'WHERE', 'FROM', 'JOIN', 'HAVING', 'ORDER_BY', 'LIMIT', 'GROUP_BY', 'IUE'},
    'row_partial_overlap': {'SELECT', 'WHERE', 'FROM', 'JOIN', 'HAVING', 'ORDER_BY', 'LIMIT', 'GROUP_BY', 'IUE'},
    'row_emptied': {'SELECT', 'WHERE', 'FROM', 'JOIN', 'HAVING', 'IUE'},
    'row_created': {'SELECT', 'WHERE', 'FROM', 'JOIN', 'HAVING', 'IUE'},
}


def parse_existing_clauses(sql: str) -> Set[str]:
    """Parse which clauses exist in the SQL"""
    sql_upper = sql.upper()
    existing = {'SELECT'}

    if ' FROM ' in sql_upper:
        existing.add('FROM')
    if re.search(r'\bJOIN\b', sql_upper):
        existing.add('JOIN')
    if ' WHERE ' in sql_upper:
        existing.add('WHERE')
    if re.search(r'GROUP\s+BY', sql_upper):
        existing.add('GROUP_BY')
    if ' HAVING ' in sql_upper:
        existing.add('HAVING')
    if re.search(r'ORDER\s+BY', sql_upper):
        existing.add('ORDER_BY')
    if re.search(r'\bLIMIT\s+\d+', sql_upper):
        existing.add('LIMIT')
    # IUE: UNION, INTERSECT, EXCEPT detection
    if re.search(r'\bUNION\b|\bINTERSECT\b|\bEXCEPT\b', sql_upper):
        existing.add('IUE')

    return existing


# =============================================================================
# Incremental Execution (Stage 2)
# =============================================================================

def run_incremental_ablation(
    pred_sql: str,
    db_path: str,
    uncertain_diff_types: List[str],
    gold_cols: List[str] = None,
    gold_result: List[Tuple] = None,
) -> Tuple[Set[str], Dict]:
    """
    Stage 2: Narrow down causal clauses via incremental execution

    A clause is causal if its step diff matches the final diff type.

    Core idea: compare previous step vs current step
    Table column check: check gold columns after JOIN (if present) or after FROM
    """
    # Handle IUE queries separately
    if has_iue(pred_sql):
        iue_result = run_iue_ablation(pred_sql, gold_result, db_path, gold_cols)
        if iue_result:
            # Extract causal clauses from IUE ablation results
            step_diffs = iue_result.get('step_diffs', {})
            causal_clauses = set()
            uncertain_set = set(uncertain_diff_types)

            for clause, diff_types in step_diffs.items():
                if clause.startswith('IUE_PART_') or clause == 'IUE':
                    for diff in diff_types:
                        if diff in uncertain_set or diff in ['exec_error']:
                            causal_clauses.add(clause)
                            break

            # IUE fallback: if nothing else found, IUE itself is the cause
            if not causal_clauses:
                causal_clauses.add('IUE')

            return causal_clauses, {
                'is_iue': True,
                'iue_operator': iue_result.get('iue_operator'),
                'step_diffs': step_diffs,
            }

    clauses = parse_sql_clauses(pred_sql)
    ablation_sqls = build_ablation_sqls(clauses)

    details = {
        'ablation_steps': [],
        'step_diffs': {},
        'table_column_check': None,
    }

    if not ablation_sqls:
        return set(), details

    # Check if JOIN exists
    has_join = any(clause_type == 'JOIN' for clause_type, _ in ablation_sqls)
    details['has_join'] = has_join

    # Diff type categories
    ROW_DIFFS = {'row_emptied', 'row_created', 'row_subset', 'row_superset',
                 'row_disjoint', 'row_partial_overlap'}
    COL_DIFFS = {'col_count_diff', 'col_name_diff'}

    final_has_row_diff = bool(set(uncertain_diff_types) & ROW_DIFFS)
    final_has_col_diff = bool(set(uncertain_diff_types) & COL_DIFFS)
    final_has_value_diff = 'value_diff' in uncertain_diff_types

    causal_clauses = set()
    prev_result = None
    prev_cols = None

    for clause_type, sql in ablation_sqls:
        result, col_names = execute_sql(sql, db_path)

        details['ablation_steps'].append({
            'clause': clause_type,
            'sql': sql[:100] + '...' if len(sql) > 100 else sql,
            'success': result is not None,
        })

        if result is None:
            continue

        # FROM step
        if clause_type == 'FROM':
            details['step_diffs']['FROM'] = ['from_reference']

            # If no JOIN, check directly after FROM
            if not has_join and gold_cols and col_names:
                # Exclude aggregate expressions (COUNT, SUM, AVG, etc.)
                # Columns with '(' are treated as computed columns
                gold_cols_filtered = [c for c in gold_cols if '(' not in c]

                if gold_cols_filtered:  # Check only when actual columns are present
                    gold_cols_normalized = set(normalize_column_names(gold_cols_filtered))
                    table_cols_normalized = set(normalize_column_names(col_names))
                    missing_cols = gold_cols_normalized - table_cols_normalized

                    details['table_column_check'] = {
                        'check_point': 'FROM',
                        'gold_cols_exist': len(missing_cols) == 0,
                        'missing_cols': list(missing_cols),
                        'gold_cols': list(gold_cols_normalized),
                        'table_cols': list(table_cols_normalized),
                    }

                    if missing_cols:
                        causal_clauses.add('FROM')
                        details['step_diffs']['FROM'] = ['table_col_missing']

            prev_result = result
            prev_cols = col_names
            continue

        # JOIN step
        if clause_type == 'JOIN':
            details['step_diffs']['JOIN'] = ['join_reference']

            # Check gold columns after JOIN (covers all FROM+JOIN tables)
            if gold_cols and col_names:
                # Exclude aggregate expressions
                gold_cols_filtered = [c for c in gold_cols if '(' not in c]

                if gold_cols_filtered:
                    gold_cols_normalized = set(normalize_column_names(gold_cols_filtered))
                    table_cols_normalized = set(normalize_column_names(col_names))
                    missing_cols = gold_cols_normalized - table_cols_normalized

                    details['table_column_check'] = {
                        'check_point': 'JOIN',
                        'gold_cols_exist': len(missing_cols) == 0,
                        'missing_cols': list(missing_cols),
                        'gold_cols': list(gold_cols_normalized),
                        'table_cols': list(table_cols_normalized),
                    }

                    if missing_cols:
                        # Wrong table selection -> both FROM and JOIN are causal
                        causal_clauses.add('FROM')
                        causal_clauses.add('JOIN')
                        details['step_diffs']['JOIN'] = ['table_col_missing']

            prev_result = result
            prev_cols = col_names
            continue

        if prev_result is not None:
            # Compute step diff: prev step vs current step
            step_diff_types, _ = classify_diff_type(prev_result, result, prev_cols, col_names)

            details['step_diffs'][clause_type] = step_diff_types

            step_has_row_diff = bool(set(step_diff_types) & ROW_DIFFS)
            step_has_col_diff = bool(set(step_diff_types) & COL_DIFFS)
            step_has_value_diff = 'value_diff' in step_diff_types

            # Match: causal if step diff matches final diff type
            if final_has_row_diff and step_has_row_diff:
                causal_clauses.add(normalize_clause_name(clause_type))
            if final_has_col_diff and step_has_col_diff:
                causal_clauses.add(normalize_clause_name(clause_type))
            if final_has_value_diff and step_has_value_diff:
                causal_clauses.add(normalize_clause_name(clause_type))

        prev_result = result
        prev_cols = col_names

    return causal_clauses, details


# =============================================================================
# Main Function (Stage 1 + Stage 2 Combined)
# =============================================================================

def find_causal_clauses_v49(
    gold_result: List[Tuple],
    pred_result: List[Tuple],
    pred_sql: str,
    db_path: str,
    gold_cols: List[str] = None,
    pred_cols: List[str] = None,
) -> Tuple[List[str], Dict]:
    """
    EXPO-SQL: Combined (Stage 1 + Stage 2)

    Stage 1: Certain diff types handled by rule-based mapping
    Stage 2: Uncertain diff types narrowed down via ablation

    Returns:
        (causal_clauses, details)
    """
    # 1. Compute final diff
    final_diff_types, final_diff_details = classify_diff_type(
        gold_result, pred_result, gold_cols, pred_cols
    )

    details = {
        'final_diff_types': final_diff_types,
        'final_diff_details': final_diff_details,
        'method': 'combined',
    }

    if final_diff_types == ['no_diff']:
        return [], details

    # 2. Parse existing clauses in SQL
    existing_clauses = parse_existing_clauses(pred_sql)
    details['existing_clauses'] = list(existing_clauses)

    causal_clauses = set()
    certain_diffs = []
    uncertain_diffs = []

    # 3. Classify diff types (certain vs uncertain)
    for dt in final_diff_types:
        if dt in CERTAIN_MAPPING:
            certain_diffs.append(dt)
        elif dt in UNCERTAIN_MAPPING:
            uncertain_diffs.append(dt)

    details['certain_diffs'] = certain_diffs
    details['uncertain_diffs'] = uncertain_diffs

    # 4. Stage 1: rule-based for certain types
    for dt in certain_diffs:
        candidates = CERTAIN_MAPPING[dt]
        causal_clauses.update(candidates & existing_clauses)

    # Normalize
    causal_clauses = {normalize_clause_name(c) for c in causal_clauses}
    details['from_rule_based'] = list(causal_clauses)

    # 5. Stage 2: ablation for uncertain types
    if uncertain_diffs:
        # First, gather candidate clauses
        candidates_for_ablation = set()
        for dt in uncertain_diffs:
            candidates_for_ablation.update(UNCERTAIN_MAPPING.get(dt, set()))
        candidates_for_ablation = candidates_for_ablation & existing_clauses
        candidates_for_ablation = {normalize_clause_name(c) for c in candidates_for_ablation}

        details['candidates_for_ablation'] = list(candidates_for_ablation)

        # Narrow down via ablation (pass gold_cols, gold_result)
        ablation_result, ablation_details = run_incremental_ablation(
            pred_sql, db_path, uncertain_diffs, gold_cols, gold_result
        )

        details['ablation_details'] = ablation_details
        details['from_ablation'] = list(ablation_result)

        # EXPO-SQL logic: narrow down candidates via INTERSECTION with ablation results
        # - ablation_found ∩ candidates = final uncertain causal
        # - if ablation finds nothing, exclude uncertain (keep only certain)
        #
        # Result: higher precision; recall depends on ablation accuracy

        if ablation_result:
            # Use intersection of ablation results and candidates
            narrowed = ablation_result & candidates_for_ablation
            causal_clauses.update(narrowed)
            details['narrowed_by_ablation'] = list(narrowed)
        else:
            # If ablation finds nothing, exclude uncertain clauses
            # (keep only those from certain_diffs)
            details['narrowed_by_ablation'] = []

    result = list(causal_clauses)
    details['causal_clauses'] = result

    return result, details


# =============================================================================
# Penalty computation
# =============================================================================

def calculate_penalties_v49(
    causal_clauses: List[str],
    clause_segments: Dict[str, Tuple[int, int]],
) -> Dict[str, float]:
    """Distribute equal penalty across causal clauses."""
    if not causal_clauses:
        return {}

    penalty_per_clause = 1.0 / len(causal_clauses)
    penalties = {}

    for clause in causal_clauses:
        norm_clause = normalize_clause_name(clause)
        if norm_clause in clause_segments or norm_clause in ['JOIN', 'FROM']:
            penalties[norm_clause] = penalty_per_clause

    return penalties


def compute_segment_rewards_v49(
    causal_clauses: List[str],
    clause_segments: Dict[str, Tuple[int, int]],
    total_segments: int,
    base_reward: float = 0.5,
    penalty_scale: float = -1.0,
) -> List[float]:
    """Compute reward per segment."""
    rewards = [base_reward] * total_segments

    if not causal_clauses:
        return rewards

    penalties = calculate_penalties_v49(causal_clauses, clause_segments)

    for clause, penalty in penalties.items():
        if clause in clause_segments:
            start_idx, end_idx = clause_segments[clause]
            segment_reward = base_reward + penalty * penalty_scale
            for i in range(start_idx, end_idx + 1):
                if i < total_segments:
                    rewards[i] = segment_reward

    return rewards


def analyze_mismatch_v49(
    gold_result: List[Tuple],
    pred_result: List[Tuple],
    pred_sql: str,
    db_path: str,
    clause_segments: Dict[str, Tuple[int, int]],
    total_segments: int,
    gold_cols: List[str] = None,
    pred_cols: List[str] = None,
) -> Dict[str, Any]:
    """Main function for mismatch analysis (EXPO-SQL)."""
    causal_clauses, details = find_causal_clauses_v49(
        gold_result, pred_result, pred_sql, db_path, gold_cols, pred_cols
    )

    # Add IUE segments for IUE queries
    effective_segments = clause_segments.copy() if clause_segments else {}
    ablation_details = details.get('ablation_details', {})
    if ablation_details.get('is_iue', False):
        iue_segments = compute_iue_segments(pred_sql, total_segments)
        effective_segments.update(iue_segments)
        details['iue_segments'] = iue_segments

    segment_rewards = compute_segment_rewards_v49(
        causal_clauses, effective_segments, total_segments
    )

    return {
        'causal_clauses': causal_clauses,
        'segment_rewards': segment_rewards,
        'final_diff_types': details.get('final_diff_types', []),
        'analysis_details': details,
    }
