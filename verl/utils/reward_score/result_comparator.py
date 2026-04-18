"""
Result Comparator for Mismatch Analysis

Compares Gold and Pred execution results to identify causal clause groups.

Clause Groups:
- SELECT_GROUP: SELECT (columns, calculations, aggregations)
- FILTERING_GROUP: WHERE, JOIN, GROUP BY, HAVING, DISTINCT (row filtering)
- ORDERING_GROUP: ORDER BY (row ordering)
- LIMITING_GROUP: LIMIT, OFFSET (row count limiting)

V2 Enhancement:
- Use cursor.description column names for better SELECT analysis
- Detect aggregation patterns in column names
"""

from typing import List, Tuple, Optional, Dict, Any, Set
import re


# Clause groups for broad categorization
SELECT_GROUP = ['SELECT']
FILTERING_GROUP = ['WHERE', 'JOIN', 'GROUP_BY', 'HAVING']
ORDERING_GROUP = ['ORDER_BY']
LIMITING_GROUP = ['LIMIT']

# Aggregation patterns in column names
AGGREGATION_PATTERNS = [
    r'^COUNT\s*\(',
    r'^SUM\s*\(',
    r'^AVG\s*\(',
    r'^MIN\s*\(',
    r'^MAX\s*\(',
    r'^GROUP_CONCAT\s*\(',
]


def is_aggregation_column(col_name: str) -> bool:
    """Check if column name indicates an aggregation."""
    if not col_name:
        return False
    col_upper = col_name.upper()
    for pattern in AGGREGATION_PATTERNS:
        if re.match(pattern, col_upper):
            return True
    return False


def normalize_column_names(col_names: List[str]) -> List[str]:
    """Normalize column names for comparison (lowercase, strip)."""
    if not col_names:
        return []
    return [c.lower().strip() if c else '' for c in col_names]


def compare_column_names(
    gold_cols: List[str],
    pred_cols: List[str],
) -> Dict[str, Any]:
    """
    Compare column names from cursor.description.

    Returns analysis of column name differences.
    """
    result = {
        'gold_cols': gold_cols,
        'pred_cols': pred_cols,
        'count_match': len(gold_cols) == len(pred_cols),
        'names_match': False,
        'gold_has_agg': False,
        'pred_has_agg': False,
        'agg_mismatch': False,
    }

    # Normalize for comparison
    gold_norm = normalize_column_names(gold_cols)
    pred_norm = normalize_column_names(pred_cols)

    # Check if names match (order-sensitive first)
    result['names_match'] = gold_norm == pred_norm

    # Check if names match as sets (order-insensitive)
    result['names_match_unordered'] = set(gold_norm) == set(pred_norm)

    # Check for aggregations
    for col in gold_cols:
        if is_aggregation_column(col):
            result['gold_has_agg'] = True
            break

    for col in pred_cols:
        if is_aggregation_column(col):
            result['pred_has_agg'] = True
            break

    # Aggregation mismatch: one has aggregation, other doesn't
    result['agg_mismatch'] = result['gold_has_agg'] != result['pred_has_agg']

    return result


def compare_results(
    gold_result: List[Tuple],
    pred_result: List[Tuple],
    gold_sql: str,
    pred_sql: str,
    gold_col_names: List[str] = None,
    pred_col_names: List[str] = None,
) -> Tuple[Optional[List[str]], Dict]:
    """
    Compare execution results to identify which clause(s) caused the mismatch.

    Args:
        gold_result: List of tuples from gold SQL execution
        pred_result: List of tuples from pred SQL execution
        gold_sql: Gold SQL string (for context)
        pred_sql: Pred SQL string (for context)
        gold_col_names: Column names from gold cursor.description (optional)
        pred_col_names: Column names from pred cursor.description (optional)

    Returns:
        (causal_clauses, details)
        - causal_clauses: List of clause types that likely caused mismatch, or None if can't determine
        - details: Analysis details
    """
    details = {
        'gold_row_count': len(gold_result) if gold_result else 0,
        'pred_row_count': len(pred_result) if pred_result else 0,
        'gold_col_count': len(gold_result[0]) if gold_result and gold_result[0] else 0,
        'pred_col_count': len(pred_result[0]) if pred_result and pred_result[0] else 0,
        'analysis_type': None,
        'causal_reason': None,
        'gold_col_names': gold_col_names,
        'pred_col_names': pred_col_names,
    }

    # V2: Analyze column names if available
    col_name_analysis = None
    if gold_col_names and pred_col_names:
        col_name_analysis = compare_column_names(gold_col_names, pred_col_names)
        details['col_name_analysis'] = col_name_analysis

    # Empty results
    if not gold_result and not pred_result:
        details['analysis_type'] = 'both_empty'
        return None, details  # Can't determine

    if not gold_result or not pred_result:
        details['analysis_type'] = 'one_empty'
        if not pred_result and gold_result:
            # Pred returned nothing - filtering too restrictive
            details['causal_reason'] = 'pred_empty_gold_has_rows'
            return FILTERING_GROUP, details
        else:
            # Gold returned nothing - unusual
            details['causal_reason'] = 'gold_empty_pred_has_rows'
            return None, details

    gold_rows = len(gold_result)
    pred_rows = len(pred_result)
    gold_cols = len(gold_result[0]) if gold_result[0] else 0
    pred_cols = len(pred_result[0]) if pred_result[0] else 0

    # Case 1: Check for compound issues (both column and row differences)
    col_diff = (gold_cols != pred_cols)
    row_diff = (gold_rows != pred_rows)

    # V2: Also check column names if available
    col_names_diff = False
    if col_name_analysis and not col_name_analysis['names_match_unordered']:
        col_names_diff = True

    if col_diff and row_diff:
        # Both column count and row count differ → SELECT + FILTERING
        details['analysis_type'] = 'column_and_row_diff'
        details['causal_reason'] = f'gold=({gold_rows}rows,{gold_cols}cols), pred=({pred_rows}rows,{pred_cols}cols)'
        return SELECT_GROUP + FILTERING_GROUP, details

    if col_diff:
        # Only column count differs → SELECT group
        details['analysis_type'] = 'column_count_diff'
        details['causal_reason'] = f'gold_cols={gold_cols}, pred_cols={pred_cols}'
        return SELECT_GROUP, details

    # V2: Column count same but column names differ → SELECT group
    if col_names_diff and not row_diff:
        details['analysis_type'] = 'column_names_diff'
        details['causal_reason'] = f'same_count_but_diff_names: gold={gold_col_names}, pred={pred_col_names}'
        return SELECT_GROUP, details

    # Case 2: Same columns, check row-level differences
    gold_set = set(gold_result)
    pred_set = set(pred_result)

    common_rows = gold_set & pred_set
    gold_only = gold_set - pred_set
    pred_only = pred_set - gold_set

    details['common_rows'] = len(common_rows)
    details['gold_only_rows'] = len(gold_only)
    details['pred_only_rows'] = len(pred_only)

    # Case 3: Exact same rows but different order → ORDER BY group
    if gold_set == pred_set and gold_result != pred_result:
        details['analysis_type'] = 'order_diff'
        details['causal_reason'] = 'same_rows_different_order'
        return ORDERING_GROUP, details

    # Case 4: Same row count, same columns, but values differ
    if gold_rows == pred_rows and len(common_rows) == 0:
        # All rows are different - check if structure is similar
        details['analysis_type'] = 'all_values_diff'

        # Check if first column (often ID/name) matches
        gold_first_cols = set(row[0] for row in gold_result)
        pred_first_cols = set(row[0] for row in pred_result)

        if gold_first_cols == pred_first_cols:
            # Same entities, different computed values → SELECT group
            details['causal_reason'] = 'same_entities_diff_values'
            return SELECT_GROUP, details
        else:
            # Different entities → FILTERING group
            details['causal_reason'] = 'different_entities'
            return FILTERING_GROUP, details

    # Case 5: Row count differs significantly
    row_ratio = min(gold_rows, pred_rows) / max(gold_rows, pred_rows) if max(gold_rows, pred_rows) > 0 else 0

    if row_ratio < 0.5:
        # Very different row counts
        details['analysis_type'] = 'row_count_very_diff'
        details['row_ratio'] = row_ratio

        if pred_rows < gold_rows:
            # Pred has fewer rows - filtering too restrictive or has LIMIT
            if 'LIMIT' in pred_sql.upper() and 'LIMIT' not in gold_sql.upper():
                details['causal_reason'] = 'pred_has_extra_limit'
                return LIMITING_GROUP, details
            else:
                details['causal_reason'] = 'pred_fewer_rows'
                return FILTERING_GROUP, details
        else:
            # Pred has more rows - filtering too permissive or missing LIMIT
            if 'LIMIT' in gold_sql.upper() and 'LIMIT' not in pred_sql.upper():
                details['causal_reason'] = 'pred_missing_limit'
                return LIMITING_GROUP, details
            else:
                details['causal_reason'] = 'pred_more_rows'
                return FILTERING_GROUP, details

    # Case 6: Partial overlap - some rows match → FILTERING group
    if len(common_rows) > 0:
        overlap_ratio = len(common_rows) / max(gold_rows, pred_rows)
        details['analysis_type'] = 'partial_overlap'
        details['overlap_ratio'] = overlap_ratio

        if len(gold_only) > len(pred_only):
            details['causal_reason'] = 'pred_missing_some_rows'
            return FILTERING_GROUP, details
        else:
            details['causal_reason'] = 'pred_has_extra_rows'
            return FILTERING_GROUP, details

    # Case 7: No overlap at all → can't determine
    details['analysis_type'] = 'no_overlap'
    details['causal_reason'] = 'completely_different_results'
    return None, details  # uniform


def analyze_mismatch(
    gold_result: List[Tuple],
    pred_result: List[Tuple],
    gold_sql: str,
    pred_sql: str,
    pred_clauses: Optional[Dict] = None,
    gold_col_names: List[str] = None,
    pred_col_names: List[str] = None,
) -> Tuple[Optional[List[str]], str, Dict]:
    """
    Main entry point for mismatch analysis.

    Args:
        gold_result: Gold SQL execution result
        pred_result: Pred SQL execution result
        gold_sql: Gold SQL string
        pred_sql: Pred SQL string
        pred_clauses: Parsed clause dict from pred SQL
        gold_col_names: Column names from gold cursor.description
        pred_col_names: Column names from pred cursor.description

    Returns:
        (causal_clauses, comparison_type, details)
        - causal_clauses: List of causal clause types, or None
        - comparison_type: 'clause_level' or 'uniform'
        - details: Analysis details
    """
    causal_clauses, details = compare_results(
        gold_result, pred_result, gold_sql, pred_sql,
        gold_col_names, pred_col_names
    )

    if causal_clauses is not None:
        # Filter to only clauses that exist in pred
        if pred_clauses:
            causal_clauses = [c for c in causal_clauses if c in pred_clauses]

        if causal_clauses:
            comparison_type = 'clause_level'
        else:
            comparison_type = 'uniform'
            causal_clauses = None
    else:
        comparison_type = 'uniform'

    details['comparison_type'] = comparison_type

    return causal_clauses, comparison_type, details


# Test
if __name__ == "__main__":
    print("=" * 60)
    print("Result Comparator Test (with Clause Groups)")
    print("=" * 60)
    print(f"\nClause Groups:")
    print(f"  SELECT_GROUP: {SELECT_GROUP}")
    print(f"  FILTERING_GROUP: {FILTERING_GROUP}")
    print(f"  ORDERING_GROUP: {ORDERING_GROUP}")
    print(f"  LIMITING_GROUP: {LIMITING_GROUP}")

    # Test 1: Same entities, different values → SELECT_GROUP
    print("\n[Test 1: Same entities, different values]")
    gold = [('Alice', 0.95), ('Bob', 0.85)]
    pred = [('Alice', 95), ('Bob', 85)]
    causal, comp_type, details = analyze_mismatch(gold, pred, "", "")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    # Test 2: Different row counts → FILTERING_GROUP
    print("\n[Test 2: Pred has fewer rows]")
    gold = [('Alice',), ('Bob',), ('Charlie',), ('Diana',)]
    pred = [('Alice',), ('Bob',)]
    causal, comp_type, details = analyze_mismatch(gold, pred, "", "")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    # Test 3: Same rows, different order → ORDERING_GROUP
    print("\n[Test 3: Same rows, different order]")
    gold = [('Alice', 1), ('Bob', 2), ('Charlie', 3)]
    pred = [('Charlie', 3), ('Bob', 2), ('Alice', 1)]
    causal, comp_type, details = analyze_mismatch(gold, pred, "", "")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    # Test 4: Different column count → SELECT_GROUP
    print("\n[Test 4: Different column count]")
    gold = [('Alice', 25, 'NYC')]
    pred = [('Alice', 25)]
    causal, comp_type, details = analyze_mismatch(gold, pred, "", "")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    # Test 5: Completely different → uniform
    print("\n[Test 5: Completely different results]")
    gold = [('Alice', 1), ('Bob', 2)]
    pred = [('X', 100), ('Y', 200), ('Z', 300)]
    causal, comp_type, details = analyze_mismatch(gold, pred, "", "")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    # Test 6: Pred has extra LIMIT → LIMITING_GROUP
    print("\n[Test 6: Pred has extra LIMIT]")
    gold = [('A',), ('B',), ('C',), ('D',), ('E',)]
    pred = [('A',), ('B',), ('C',)]
    causal, comp_type, details = analyze_mismatch(gold, pred, "SELECT x FROM t", "SELECT x FROM t LIMIT 3")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    # Test 7: Pred missing LIMIT → LIMITING_GROUP
    print("\n[Test 7: Pred missing LIMIT]")
    gold = [('A',), ('B',), ('C',)]
    pred = [('A',), ('B',), ('C',), ('D',), ('E',)]
    causal, comp_type, details = analyze_mismatch(gold, pred, "SELECT x FROM t LIMIT 3", "SELECT x FROM t")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    # Test 8: Pred empty → FILTERING_GROUP
    print("\n[Test 8: Pred returns empty]")
    gold = [('A',), ('B',)]
    pred = []
    causal, comp_type, details = analyze_mismatch(gold, pred, "", "")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    print("\n" + "=" * 60)
    print("V2 Tests: Column Name Analysis")
    print("=" * 60)

    # Test 9: Same values, different column names → SELECT_GROUP
    print("\n[Test 9: Same values, different column names]")
    gold = [(100,)]
    pred = [(100,)]
    gold_cols = ['COUNT(*)']
    pred_cols = ['SUM(id)']
    causal, comp_type, details = analyze_mismatch(
        gold, pred, "", "", None, gold_cols, pred_cols
    )
    print(f"  Gold cols: {gold_cols}, Pred cols: {pred_cols}")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    # Test 10: Same column count, different column names
    print("\n[Test 10: Same column count, different column names]")
    gold = [('Alice', 25)]
    pred = [('Alice', 25)]
    gold_cols = ['name', 'age']
    pred_cols = ['name', 'score']
    causal, comp_type, details = analyze_mismatch(
        gold, pred, "", "", None, gold_cols, pred_cols
    )
    print(f"  Gold cols: {gold_cols}, Pred cols: {pred_cols}")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    # Test 11: Aggregation vs non-aggregation
    print("\n[Test 11: Aggregation vs non-aggregation]")
    gold = [(50,)]
    pred = [(50,)]
    gold_cols = ['COUNT(*)']
    pred_cols = ['id']
    causal, comp_type, details = analyze_mismatch(
        gold, pred, "", "", None, gold_cols, pred_cols
    )
    print(f"  Gold cols: {gold_cols}, Pred cols: {pred_cols}")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Col analysis: agg_mismatch={details.get('col_name_analysis', {}).get('agg_mismatch')}")

    # Test 12: Same column names (should not trigger SELECT)
    print("\n[Test 12: Same column names, different values]")
    gold = [(50,)]
    pred = [(60,)]
    gold_cols = ['COUNT(*)']
    pred_cols = ['COUNT(*)']
    causal, comp_type, details = analyze_mismatch(
        gold, pred, "", "", None, gold_cols, pred_cols
    )
    print(f"  Gold cols: {gold_cols}, Pred cols: {pred_cols}")
    print(f"  Causal: {causal}, Type: {comp_type}")
    print(f"  Reason: {details.get('causal_reason')}")

    print("\n" + "=" * 60)
    print("Test Complete")
