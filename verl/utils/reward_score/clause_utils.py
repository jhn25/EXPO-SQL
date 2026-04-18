"""
Standalone utility functions for clause identification evaluation.
No external dependencies - all required functions implemented here.
"""

import re
import sqlite3
from typing import Dict, List, Tuple, Set, Optional, Any
from collections import OrderedDict


# =============================================================================
# normalize_clause_name
# =============================================================================

def normalize_clause_name(clause: str) -> str:
    """Normalize clause name to standard format"""
    if clause is None:
        return ''
    clause = clause.upper().strip()

    # Normalize variations
    mappings = {
        'GROUP BY': 'GROUP_BY',
        'GROUPBY': 'GROUP_BY',
        'ORDER BY': 'ORDER_BY',
        'ORDERBY': 'ORDER_BY',
        'UNION': 'IUE',
        'INTERSECT': 'IUE',
        'EXCEPT': 'IUE',
    }

    return mappings.get(clause, clause)


# =============================================================================
# classify_diff_type
# =============================================================================

def classify_diff_type(
    gold_result: List[Tuple],
    pred_result: List[Tuple],
    gold_cols: List[str] = None,
    pred_cols: List[str] = None,
) -> Tuple[List[str], Dict]:
    """
    Classify the difference between gold and pred results.

    Returns:
        (diff_types, details)
    """
    details = {}
    diff_types = []

    # Handle None/empty cases
    if gold_result is None or pred_result is None:
        if gold_result is None and pred_result is None:
            return ['no_diff'], details
        elif gold_result is None:
            return ['row_created'], details
        else:
            return ['row_emptied'], details

    # Convert to list of tuples
    gold_set = set(tuple(r) if isinstance(r, (list, tuple)) else (r,) for r in gold_result)
    pred_set = set(tuple(r) if isinstance(r, (list, tuple)) else (r,) for r in pred_result)
    gold_list = [tuple(r) if isinstance(r, (list, tuple)) else (r,) for r in gold_result]
    pred_list = [tuple(r) if isinstance(r, (list, tuple)) else (r,) for r in pred_result]

    # Empty result handling
    if len(gold_list) == 0 and len(pred_list) == 0:
        return ['no_diff'], details
    if len(gold_list) == 0:
        return ['row_created'], details
    if len(pred_list) == 0:
        return ['row_emptied'], details

    # Column count check
    if gold_list and pred_list:
        gold_col_count = len(gold_list[0]) if gold_list[0] else 0
        pred_col_count = len(pred_list[0]) if pred_list[0] else 0
        if gold_col_count != pred_col_count:
            diff_types.append('col_count_diff')
            details['gold_col_count'] = gold_col_count
            details['pred_col_count'] = pred_col_count

    # Column name check
    if gold_cols and pred_cols:
        gold_cols_normalized = [c.lower().strip() for c in gold_cols]
        pred_cols_normalized = [c.lower().strip() for c in pred_cols]
        if gold_cols_normalized != pred_cols_normalized:
            diff_types.append('col_name_diff')

    # Row set comparison
    if gold_set == pred_set:
        # Same set of rows - check order
        if gold_list == pred_list:
            if not diff_types:
                return ['no_diff'], details
        else:
            # Check for dedup
            if len(gold_list) != len(gold_set) or len(pred_list) != len(pred_set):
                diff_types.append('row_dedup_diff')
            else:
                diff_types.append('row_order_diff')
    else:
        # Different sets
        common = gold_set & pred_set
        only_gold = gold_set - pred_set
        only_pred = pred_set - gold_set

        if len(common) == 0:
            diff_types.append('row_disjoint')
        elif len(only_gold) == 0:
            # pred is superset
            diff_types.append('row_superset')
        elif len(only_pred) == 0:
            # gold is superset (pred is subset)
            diff_types.append('row_subset')
        else:
            diff_types.append('row_partial_overlap')

        details['common_rows'] = len(common)
        details['only_gold'] = len(only_gold)
        details['only_pred'] = len(only_pred)

    # Value diff check (when same structure but different values)
    if not diff_types and gold_list and pred_list:
        if len(gold_list) == len(pred_list) and len(gold_list[0]) == len(pred_list[0]):
            has_value_diff = False
            for g_row, p_row in zip(gold_list, pred_list):
                for g_val, p_val in zip(g_row, p_row):
                    if str(g_val).lower().strip() != str(p_val).lower().strip():
                        has_value_diff = True
                        break
                if has_value_diff:
                    break
            if has_value_diff:
                diff_types.append('value_diff')

    if not diff_types:
        diff_types = ['no_diff']

    return diff_types, details


# =============================================================================
# parse_sql_clauses
# =============================================================================

def parse_sql_clauses(sql: str) -> OrderedDict:
    """
    Parse SQL into clause segments.
    Returns OrderedDict with clause_type -> sql_fragment
    """
    clauses = OrderedDict()
    sql_upper = sql.upper()

    # Simple regex-based parsing
    patterns = [
        ('SELECT', r'\bSELECT\b'),
        ('FROM', r'\bFROM\b'),
        ('JOIN', r'\b(INNER\s+JOIN|LEFT\s+JOIN|RIGHT\s+JOIN|JOIN)\b'),
        ('WHERE', r'\bWHERE\b'),
        ('GROUP_BY', r'\bGROUP\s+BY\b'),
        ('HAVING', r'\bHAVING\b'),
        ('ORDER_BY', r'\bORDER\s+BY\b'),
        ('LIMIT', r'\bLIMIT\b'),
    ]

    positions = []
    for clause_type, pattern in patterns:
        match = re.search(pattern, sql_upper)
        if match:
            positions.append((match.start(), clause_type, match.end()))

    # Sort by position
    positions.sort(key=lambda x: x[0])

    # Extract segments
    for i, (start, clause_type, _) in enumerate(positions):
        if i + 1 < len(positions):
            end = positions[i + 1][0]
        else:
            end = len(sql)
        clauses[clause_type] = sql[start:end].strip()

    return clauses


# =============================================================================
# build_ablation_sqls
# =============================================================================

CLAUSE_ORDER = ['SELECT', 'FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'ORDER_BY', 'LIMIT']

CLAUSE_DEPENDENCIES = {
    'SELECT': [],
    'FROM': ['SELECT'],
    'JOIN': ['SELECT', 'FROM'],
    'WHERE': ['SELECT', 'FROM', 'JOIN'],
    'GROUP_BY': ['SELECT', 'FROM', 'JOIN', 'WHERE'],
    'HAVING': ['SELECT', 'FROM', 'JOIN', 'WHERE', 'GROUP_BY'],
    'ORDER_BY': ['SELECT', 'FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING'],
    'LIMIT': ['SELECT', 'FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'ORDER_BY'],
}


def build_ablation_sqls(clauses: OrderedDict) -> List[Tuple[str, str]]:
    """
    Build incremental SQLs for ablation analysis.
    Returns list of (clause_type, sql) tuples.
    """
    ablation_sqls = []

    # Get SELECT and FROM
    select_clause = clauses.get('SELECT', 'SELECT *')
    from_clause = clauses.get('FROM', '')

    if not from_clause:
        return []

    # Add JOIN if exists
    join_clause = clauses.get('JOIN', '')

    # Basic FROM query
    # If JOIN exists, change to SELECT * to avoid alias reference issues (e.g., T2.col)
    if join_clause:
        from_sql = f"SELECT * {from_clause}"
        base_sql = f"{select_clause} {from_clause} {join_clause}"
    else:
        from_sql = f"{select_clause} {from_clause}"
        base_sql = from_sql
    ablation_sqls.append(('FROM', from_sql))

    # Add JOIN
    if join_clause:
        ablation_sqls.append(('JOIN', base_sql))

    # Add other clauses incrementally
    for clause_type in ['WHERE', 'GROUP_BY', 'HAVING', 'ORDER_BY', 'LIMIT']:
        if clause_type in clauses:
            base_sql = f"{base_sql} {clauses[clause_type]}"
            ablation_sqls.append((clause_type, base_sql))

    return ablation_sqls


# =============================================================================
# execute_sql
# =============================================================================

def execute_sql(sql: str, db_path: str, timeout: int = 3) -> Tuple[Optional[List[Tuple]], Optional[List[str]]]:
    """
    Execute SQL on SQLite database with timeout.
    Returns (results, column_names) or (None, None) on error.
    """
    import time
    start_time = time.time()

    def progress_handler():
        if time.time() - start_time > timeout:
            return 1
        return 0

    try:
        conn = sqlite3.connect(db_path, timeout=timeout)
        conn.set_progress_handler(progress_handler, 100)
        cursor = conn.cursor()
        cursor.execute(sql)
        result = cursor.fetchall()
        col_names = [desc[0] for desc in cursor.description] if cursor.description else []
        conn.close()
        return result, col_names
    except Exception as e:
        return None, None


# =============================================================================
# normalize_column_names
# =============================================================================

def normalize_column_names(cols: List[str]) -> List[str]:
    """Normalize column names for comparison"""
    normalized = []
    for col in cols:
        # Remove table prefix (e.g., "T1.name" -> "name")
        if '.' in col:
            col = col.split('.')[-1]
        normalized.append(col.lower().strip())
    return normalized


# =============================================================================
# IUE (UNION/INTERSECT/EXCEPT) handling
# =============================================================================

def has_iue(sql: str) -> bool:
    """Check if SQL contains IUE operators"""
    sql_upper = sql.upper()
    return bool(re.search(r'\bUNION\b|\bINTERSECT\b|\bEXCEPT\b', sql_upper))


def run_iue_ablation(
    pred_sql: str,
    gold_result: List[Tuple],
    db_path: str,
    gold_cols: List[str] = None,
) -> Optional[Dict]:
    """Run ablation for IUE queries"""
    sql_upper = pred_sql.upper()

    # Detect IUE operator
    iue_match = re.search(r'\b(UNION|INTERSECT|EXCEPT)\b', sql_upper)
    if not iue_match:
        return None

    iue_operator = iue_match.group(1)

    # Split by IUE operator (simple approach)
    parts = re.split(rf'\b{iue_operator}\b(\s+ALL\b)?', pred_sql, flags=re.IGNORECASE)
    parts = [p.strip() for p in parts if p and p.strip()]

    step_diffs = {}
    for i, part in enumerate(parts):
        result, cols = execute_sql(part, db_path)
        if result is not None and gold_result is not None:
            diff_types, _ = classify_diff_type(gold_result, result, gold_cols, cols)
            step_diffs[f'IUE_PART_{i}'] = diff_types

    return {
        'iue_operator': iue_operator,
        'step_diffs': step_diffs,
    }


def compute_iue_segments(sql: str, total_segments: int) -> Dict[str, Tuple[int, int]]:
    """Compute segment indices for IUE parts"""
    # Simple implementation - assign IUE to middle segments
    if total_segments <= 2:
        return {'IUE': (0, total_segments - 1)}

    mid = total_segments // 2
    return {'IUE': (mid - 1, mid + 1)}


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    # Test classify_diff_type
    gold = [(1, 'a'), (2, 'b')]
    pred = [(1, 'a'), (2, 'b')]
    print(f"Same: {classify_diff_type(gold, pred)}")

    pred = [(2, 'b'), (1, 'a')]
    print(f"Order diff: {classify_diff_type(gold, pred)}")

    pred = [(1, 'a')]
    print(f"Subset: {classify_diff_type(gold, pred)}")

    pred = [(3, 'c')]
    print(f"Disjoint: {classify_diff_type(gold, pred)}")

    # Test parse_sql_clauses
    sql = "SELECT name FROM users WHERE age > 10 ORDER BY name"
    print(f"Parsed: {parse_sql_clauses(sql)}")
