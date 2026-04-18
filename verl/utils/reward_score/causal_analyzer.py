"""
Causal Analyzer for SQL Mismatch (V4 Enhanced)

Analyzes which SQL clauses cause the result mismatch.

V4 Enhancements:
- Partial Execution: Execute SQL step-by-step to find divergence point
- Result Diff Analysis: Analyze differences in results to infer cause
"""

import re
import sqlite3
from typing import Dict, List, Optional, Tuple, Set, Any
from collections import OrderedDict

try:
    from .clause_extractor import extract_clauses, get_clause_positions, CLAUSE_TYPES
except ImportError:
    from clause_extractor import extract_clauses, get_clause_positions, CLAUSE_TYPES


# SQL execution order for partial execution
SQL_EXEC_ORDER = ['FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'SELECT', 'ORDER_BY', 'LIMIT']


def execute_sql(db_path: str, sql: str, timeout: int = 10) -> Tuple[Optional[List], Optional[str]]:
    """
    Execute SQL and return results.

    Args:
        db_path: Path to SQLite database
        sql: SQL query to execute
        timeout: Timeout in seconds

    Returns:
        (results, error_msg) - results is list of tuples, error_msg if failed
    """
    try:
        conn = sqlite3.connect(db_path, timeout=timeout)
        conn.text_factory = str
        cursor = conn.cursor()
        cursor.execute(sql)
        results = cursor.fetchall()
        conn.close()
        return results, None
    except Exception as e:
        return None, str(e)


def results_match(result1: Optional[List], result2: Optional[List], ignore_order: bool = True) -> bool:
    """
    Check if two SQL results match.

    Args:
        result1: First result set
        result2: Second result set
        ignore_order: If True, compare as sets (ignore ORDER BY)

    Returns:
        True if results match
    """
    if result1 is None or result2 is None:
        return False

    if ignore_order:
        # Compare as sets of tuples
        return set(result1) == set(result2)
    else:
        # Compare as ordered lists
        return result1 == result2


def extract_clause_text(sql: str, clause_type: str) -> Optional[str]:
    """
    Extract the text of a specific clause from SQL.

    Args:
        sql: SQL query
        clause_type: Type of clause (SELECT, FROM, WHERE, etc.)

    Returns:
        Clause text or None if not found
    """
    positions = get_clause_positions(sql)

    if clause_type not in positions:
        return None

    start, end = positions[clause_type]
    return sql[start:end].strip()


def replace_clause(sql: str, clause_type: str, new_clause_text: str) -> str:
    """
    Replace a specific clause in SQL with new text.

    Args:
        sql: Original SQL query
        clause_type: Type of clause to replace
        new_clause_text: New clause text

    Returns:
        Modified SQL with replaced clause
    """
    positions = get_clause_positions(sql)

    if clause_type not in positions:
        # Clause doesn't exist in original, need to add it
        # This is complex - for now, return original
        return sql

    start, end = positions[clause_type]

    # Ensure proper spacing
    prefix = sql[:start]
    suffix = sql[end:]

    # Add space if needed
    if prefix and not prefix.endswith(' ') and not new_clause_text.startswith(' '):
        prefix = prefix + ' '
    if suffix and not suffix.startswith(' ') and not new_clause_text.endswith(' '):
        new_clause_text = new_clause_text + ' '

    # Build new SQL
    new_sql = prefix + new_clause_text.strip() + ' ' + suffix.strip()

    # Clean up multiple spaces
    new_sql = re.sub(r'\s+', ' ', new_sql).strip()

    return new_sql


def find_causal_clauses(
    pred_sql: str,
    gold_sql: str,
    db_path: str,
    check_clauses: Optional[List[str]] = None,
    timeout: int = 5
) -> Dict[str, Any]:
    """
    Find which clauses cause the result mismatch.

    Method: Replace each pred clause with gold clause one by one,
    check if results become correct.

    Args:
        pred_sql: Predicted SQL (causes mismatch)
        gold_sql: Gold SQL (correct)
        db_path: Path to database
        check_clauses: List of clause types to check (default: all)
        timeout: SQL execution timeout

    Returns:
        Dictionary with:
            - causal_clauses: List of clause types that cause mismatch
            - analysis_details: Per-clause analysis results
            - gold_result: Gold SQL result
            - pred_result: Pred SQL result
    """
    if check_clauses is None:
        check_clauses = ['SELECT', 'FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'ORDER_BY', 'LIMIT']

    # Execute gold and pred
    gold_result, gold_error = execute_sql(db_path, gold_sql, timeout)
    pred_result, pred_error = execute_sql(db_path, pred_sql, timeout)

    result = {
        'causal_clauses': [],
        'analysis_details': {},
        'gold_result': gold_result,
        'pred_result': pred_result,
        'gold_error': gold_error,
        'pred_error': pred_error,
    }

    # If gold has error, can't analyze
    if gold_error:
        result['analysis_details']['error'] = f"Gold SQL error: {gold_error}"
        return result

    # If pred has error, it's an execution error not mismatch
    if pred_error:
        result['analysis_details']['error'] = f"Pred SQL error: {pred_error}"
        return result

    # Check if ORDER BY exists in either query - then order matters
    has_order_by = 'ORDER' in gold_sql.upper() or 'ORDER' in pred_sql.upper()

    # If results match, no causal clause
    if results_match(gold_result, pred_result, ignore_order=not has_order_by):
        result['analysis_details']['note'] = "Results already match"
        return result

    # Get clause texts from both SQLs
    pred_positions = get_clause_positions(pred_sql)
    gold_positions = get_clause_positions(gold_sql)

    # Test each clause
    for clause_type in check_clauses:
        # Get gold clause text
        gold_clause = extract_clause_text(gold_sql, clause_type)

        if gold_clause is None:
            # Gold doesn't have this clause
            if clause_type in pred_positions:
                # Pred has extra clause - this might be causal
                result['analysis_details'][clause_type] = {
                    'status': 'pred_has_extra',
                    'is_causal': True,  # Extra clause can cause mismatch
                }
                result['causal_clauses'].append(clause_type)
            continue

        if clause_type not in pred_positions:
            # Pred is missing this clause - this is causal
            result['analysis_details'][clause_type] = {
                'status': 'pred_missing',
                'is_causal': True,
            }
            result['causal_clauses'].append(clause_type)
            continue

        # Both have the clause - check if different
        pred_clause = extract_clause_text(pred_sql, clause_type)

        if pred_clause and pred_clause.upper().strip() == gold_clause.upper().strip():
            # Same clause
            result['analysis_details'][clause_type] = {
                'status': 'same',
                'is_causal': False,
            }
            continue

        # Clauses are different - test by replacing
        modified_sql = replace_clause(pred_sql, clause_type, gold_clause)
        modified_result, modified_error = execute_sql(db_path, modified_sql, timeout)

        if modified_error:
            result['analysis_details'][clause_type] = {
                'status': 'replace_error',
                'error': modified_error,
                'is_causal': False,  # Can't determine
            }
            continue

        # Check if replacing this clause fixes the result
        # For ORDER BY, compare with order; for others, compare as set
        ignore_order = (clause_type != 'ORDER_BY')
        is_fixed = results_match(modified_result, gold_result, ignore_order=ignore_order)

        result['analysis_details'][clause_type] = {
            'status': 'tested',
            'pred_clause': pred_clause[:50] if pred_clause else None,
            'gold_clause': gold_clause[:50] if gold_clause else None,
            'is_fixed_after_replace': is_fixed,
            'is_causal': is_fixed,  # If fixed after replace, this clause was causal
        }

        if is_fixed:
            result['causal_clauses'].append(clause_type)

    return result


def get_causal_clause_positions(
    causal_clauses: List[str],
    sql: str
) -> Dict[str, Tuple[int, int]]:
    """
    Get the character positions of causal clauses.

    Args:
        causal_clauses: List of clause types identified as causal
        sql: The pred SQL

    Returns:
        Dictionary mapping clause type to (start, end) positions
    """
    positions = get_clause_positions(sql)
    causal_positions = {}

    for clause_type in causal_clauses:
        if clause_type in positions:
            causal_positions[clause_type] = positions[clause_type]

    return causal_positions


# ============================================================================
# V4 Enhanced: Partial Execution Analysis
# ============================================================================

def build_partial_sql(
    sql: str,
    up_to_clause: str,
    use_select_star: bool = True
) -> Optional[str]:
    """
    Build a partial SQL query up to a specific clause.

    For analysis purposes, we replace SELECT with SELECT * to compare
    intermediate results regardless of column selection.

    Args:
        sql: Full SQL query
        up_to_clause: Include clauses up to (and including) this one
        use_select_star: If True, use SELECT * instead of actual SELECT

    Returns:
        Partial SQL string or None if cannot build
    """
    positions = get_clause_positions(sql)

    if not positions:
        return None

    # Determine which clauses to include based on execution order
    exec_order = ['FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'SELECT', 'ORDER_BY', 'LIMIT']

    if up_to_clause not in exec_order:
        return None

    target_idx = exec_order.index(up_to_clause)

    # Build clause list in SQL syntax order (SELECT first)
    clauses_to_include = []
    for clause in exec_order[:target_idx + 1]:
        if clause in positions:
            clauses_to_include.append(clause)

    if not clauses_to_include:
        return None

    # For partial execution, we need at least FROM
    if 'FROM' not in clauses_to_include:
        return None

    # Build SQL in proper syntax order
    sql_parts = []

    # SELECT clause (use * for intermediate comparison, or actual SELECT if target)
    if up_to_clause == 'SELECT' or up_to_clause in ['ORDER_BY', 'LIMIT']:
        if 'SELECT' in positions:
            sql_parts.append(extract_clause_text(sql, 'SELECT'))
        else:
            sql_parts.append('SELECT *')
    else:
        # For intermediate stages, use SELECT * to compare row sets
        sql_parts.append('SELECT *')

    # FROM clause
    if 'FROM' in positions:
        sql_parts.append(extract_clause_text(sql, 'FROM'))

    # JOIN clause
    if 'JOIN' in clauses_to_include and 'JOIN' in positions:
        sql_parts.append(extract_clause_text(sql, 'JOIN'))

    # WHERE clause
    if 'WHERE' in clauses_to_include and 'WHERE' in positions:
        sql_parts.append(extract_clause_text(sql, 'WHERE'))

    # GROUP BY clause
    if 'GROUP_BY' in clauses_to_include and 'GROUP_BY' in positions:
        sql_parts.append(extract_clause_text(sql, 'GROUP_BY'))

    # HAVING clause
    if 'HAVING' in clauses_to_include and 'HAVING' in positions:
        sql_parts.append(extract_clause_text(sql, 'HAVING'))

    # ORDER BY clause (only if target includes it)
    if 'ORDER_BY' in clauses_to_include and 'ORDER_BY' in positions:
        sql_parts.append(extract_clause_text(sql, 'ORDER_BY'))

    # LIMIT clause (only if target includes it)
    if 'LIMIT' in clauses_to_include and 'LIMIT' in positions:
        sql_parts.append(extract_clause_text(sql, 'LIMIT'))

    return ' '.join(sql_parts)


def find_divergence_point(
    pred_sql: str,
    gold_sql: str,
    db_path: str,
    timeout: int = 5
) -> Dict[str, Any]:
    """
    V4 Enhanced: Find the first clause where pred and gold results diverge.

    Method: Execute partial SQL queries step-by-step following SQL execution order.
    - Step 1: Compare FROM (SELECT * FROM table)
    - Step 2: Compare FROM + JOIN
    - Step 3: Compare FROM + JOIN + WHERE
    - ... and so on until results diverge

    Args:
        pred_sql: Predicted SQL query
        gold_sql: Gold SQL query
        db_path: Path to database
        timeout: SQL execution timeout

    Returns:
        Dictionary with:
            - divergence_clause: First clause where results diverge
            - all_divergent_clauses: All clauses at and after divergence point
            - step_results: Per-step comparison results
            - analysis_method: 'partial_execution'
    """
    result = {
        'divergence_clause': None,
        'all_divergent_clauses': [],
        'step_results': {},
        'analysis_method': 'partial_execution',
    }

    # Get available clauses from both SQLs
    pred_positions = get_clause_positions(pred_sql)
    gold_positions = get_clause_positions(gold_sql)

    pred_clauses = set(pred_positions.keys())
    gold_clauses = set(gold_positions.keys())
    all_clauses = pred_clauses | gold_clauses

    # Check clauses in execution order
    exec_order = ['FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'SELECT', 'ORDER_BY', 'LIMIT']

    divergence_found = False
    divergence_idx = len(exec_order)  # Default: no divergence

    for i, clause in enumerate(exec_order):
        if clause not in all_clauses:
            continue

        # Check for structural differences first
        pred_has = clause in pred_clauses
        gold_has = clause in gold_clauses

        if pred_has != gold_has:
            # One has the clause, other doesn't - this is divergence
            result['step_results'][clause] = {
                'status': 'structural_diff',
                'pred_has': pred_has,
                'gold_has': gold_has,
                'is_divergent': True,
            }
            if not divergence_found:
                result['divergence_clause'] = clause
                divergence_idx = i
                divergence_found = True
            continue

        if not pred_has:
            # Neither has this clause
            continue

        # Both have the clause - build and compare partial SQLs
        pred_partial = build_partial_sql(pred_sql, clause)
        gold_partial = build_partial_sql(gold_sql, clause)

        if pred_partial is None or gold_partial is None:
            result['step_results'][clause] = {
                'status': 'build_failed',
                'is_divergent': False,
            }
            continue

        # Execute partial SQLs
        pred_result, pred_error = execute_sql(db_path, pred_partial, timeout)
        gold_result, gold_error = execute_sql(db_path, gold_partial, timeout)

        if pred_error or gold_error:
            result['step_results'][clause] = {
                'status': 'exec_error',
                'pred_error': pred_error,
                'gold_error': gold_error,
                'is_divergent': pred_error != gold_error,  # Different errors = divergent
            }
            if pred_error != gold_error and not divergence_found:
                result['divergence_clause'] = clause
                divergence_idx = i
                divergence_found = True
            continue

        # Compare results (ignore order for non-ORDER_BY clauses)
        ignore_order = (clause != 'ORDER_BY')
        is_match = results_match(pred_result, gold_result, ignore_order=ignore_order)

        result['step_results'][clause] = {
            'status': 'compared',
            'pred_partial_sql': pred_partial[:100] if pred_partial else None,
            'gold_partial_sql': gold_partial[:100] if gold_partial else None,
            'pred_row_count': len(pred_result) if pred_result else 0,
            'gold_row_count': len(gold_result) if gold_result else 0,
            'is_match': is_match,
            'is_divergent': not is_match,
        }

        if not is_match and not divergence_found:
            result['divergence_clause'] = clause
            divergence_idx = i
            divergence_found = True

    # Collect all divergent clauses (from divergence point onwards)
    if divergence_found:
        for i, clause in enumerate(exec_order):
            if i >= divergence_idx and clause in all_clauses:
                result['all_divergent_clauses'].append(clause)

    return result


def find_causal_clauses_v4(
    pred_sql: str,
    gold_sql: str,
    db_path: str,
    timeout: int = 5
) -> Dict[str, Any]:
    """
    V4 Enhanced: Find causal clauses using both methods:
    1. Partial Execution: Find first divergence point
    2. Clause Replacement: Verify which clauses fix the issue

    Args:
        pred_sql: Predicted SQL (causes mismatch)
        gold_sql: Gold SQL (correct)
        db_path: Path to database
        timeout: SQL execution timeout

    Returns:
        Dictionary with:
            - causal_clauses: Final list of causal clauses
            - divergence_clause: First divergence point (from partial exec)
            - replacement_causal: Clauses identified by replacement test
            - analysis_details: Full analysis details
    """
    result = {
        'causal_clauses': [],
        'divergence_clause': None,
        'divergence_all_clauses': [],
        'replacement_causal': [],
        'analysis_details': {},
    }

    # Execute gold and pred first
    gold_result, gold_error = execute_sql(db_path, gold_sql, timeout)
    pred_result, pred_error = execute_sql(db_path, pred_sql, timeout)

    result['gold_result'] = gold_result
    result['pred_result'] = pred_result
    result['gold_error'] = gold_error
    result['pred_error'] = pred_error

    # If either has error, can't do proper analysis
    if gold_error:
        result['analysis_details']['error'] = f"Gold SQL error: {gold_error}"
        return result

    if pred_error:
        result['analysis_details']['error'] = f"Pred SQL error: {pred_error}"
        return result

    # Check if results already match
    has_order_by = 'ORDER' in gold_sql.upper() or 'ORDER' in pred_sql.upper()
    if results_match(gold_result, pred_result, ignore_order=not has_order_by):
        result['analysis_details']['note'] = "Results already match"
        return result

    # Method 1: Partial Execution Analysis
    divergence_result = find_divergence_point(pred_sql, gold_sql, db_path, timeout)
    result['divergence_clause'] = divergence_result['divergence_clause']
    result['divergence_all_clauses'] = divergence_result['all_divergent_clauses']
    result['analysis_details']['partial_execution'] = divergence_result['step_results']

    # Method 2: Clause Replacement Test (existing method)
    replacement_result = find_causal_clauses(pred_sql, gold_sql, db_path, timeout=timeout)
    result['replacement_causal'] = replacement_result['causal_clauses']
    result['analysis_details']['replacement_test'] = replacement_result['analysis_details']

    # Combine results:
    # - Primary: divergence point and all clauses after it
    # - Secondary: clauses verified by replacement test
    combined_causal = set()

    # Add all clauses from divergence point onwards
    if result['divergence_all_clauses']:
        combined_causal.update(result['divergence_all_clauses'])

    # Also add clauses verified by replacement test
    if result['replacement_causal']:
        combined_causal.update(result['replacement_causal'])

    # Sort by execution order
    exec_order = ['FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'SELECT', 'ORDER_BY', 'LIMIT']
    result['causal_clauses'] = [c for c in exec_order if c in combined_causal]

    return result


# ============================================================================
# Test Function
# ============================================================================

def test_causal_analyzer():
    """Test the causal analyzer."""

    print("=" * 80)
    print(" Causal Analyzer Test ")
    print("=" * 80)

    # Create test database
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, 'test.db')

        # Create and populate test database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                name TEXT,
                age INTEGER,
                city TEXT
            )
        ''')
        cursor.executemany(
            'INSERT INTO users (name, age, city) VALUES (?, ?, ?)',
            [
                ('Alice', 25, 'NYC'),
                ('Bob', 30, 'LA'),
                ('Charlie', 35, 'NYC'),
                ('Diana', 28, 'LA'),
            ]
        )
        conn.commit()
        conn.close()

        # Test cases
        test_cases = [
            # Case 1: Different WHERE condition
            {
                'name': 'Different WHERE',
                'gold': 'SELECT name FROM users WHERE age > 20',
                'pred': 'SELECT name FROM users WHERE age > 30',
                'expected_causal': ['WHERE'],
            },
            # Case 2: Different SELECT columns
            {
                'name': 'Different SELECT',
                'gold': 'SELECT name, age FROM users WHERE age > 20',
                'pred': 'SELECT name, city FROM users WHERE age > 20',
                'expected_causal': ['SELECT'],
            },
            # Case 3: Same query (no mismatch)
            {
                'name': 'Same Query',
                'gold': 'SELECT name FROM users WHERE age > 20',
                'pred': 'SELECT name FROM users WHERE age > 20',
                'expected_causal': [],
            },
            # Case 4: Different ORDER BY
            {
                'name': 'Different ORDER BY',
                'gold': 'SELECT name FROM users ORDER BY age',
                'pred': 'SELECT name FROM users ORDER BY name',
                'expected_causal': ['ORDER_BY'],
            },
            # Case 5: Multiple differences
            {
                'name': 'Multiple Differences',
                'gold': 'SELECT name FROM users WHERE age > 20 ORDER BY name',
                'pred': 'SELECT name FROM users WHERE age > 30 ORDER BY age',
                'expected_causal': ['WHERE', 'ORDER_BY'],
            },
        ]

        for tc in test_cases:
            print(f"\n[Test: {tc['name']}]")
            print(f"Gold: {tc['gold']}")
            print(f"Pred: {tc['pred']}")

            result = find_causal_clauses(tc['pred'], tc['gold'], db_path)

            print(f"\nResults:")
            print(f"  Gold Result: {result['gold_result']}")
            print(f"  Pred Result: {result['pred_result']}")
            print(f"  Causal Clauses: {result['causal_clauses']}")
            print(f"  Expected: {tc['expected_causal']}")

            # Check
            if set(result['causal_clauses']) == set(tc['expected_causal']):
                print("  ✓ PASS")
            else:
                print("  ✗ FAIL")
                print(f"  Details: {result['analysis_details']}")

            print("-" * 40)

    print("\n[Test Complete]")


def test_partial_execution():
    """Test the V4 partial execution analysis."""

    print("=" * 80)
    print(" V4 Partial Execution Test ")
    print("=" * 80)

    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, 'test.db')

        # Create more complex test database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Users table
        cursor.execute('''
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                name TEXT,
                age INTEGER,
                dept TEXT
            )
        ''')
        cursor.executemany(
            'INSERT INTO users (name, age, dept) VALUES (?, ?, ?)',
            [
                ('Alice', 25, 'Engineering'),
                ('Bob', 30, 'Engineering'),
                ('Charlie', 35, 'Sales'),
                ('Diana', 28, 'Sales'),
                ('Eve', 32, 'Marketing'),
            ]
        )

        # Orders table
        cursor.execute('''
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                user_id INTEGER,
                amount REAL
            )
        ''')
        cursor.executemany(
            'INSERT INTO orders (user_id, amount) VALUES (?, ?)',
            [
                (1, 100.0),
                (1, 200.0),
                (2, 150.0),
                (3, 300.0),
            ]
        )

        conn.commit()
        conn.close()

        # Test cases for partial execution
        test_cases = [
            # Case 1: WHERE clause divergence
            {
                'name': 'WHERE Divergence',
                'gold': 'SELECT name FROM users WHERE age > 25',
                'pred': 'SELECT name FROM users WHERE age > 30',
                'expected_divergence': 'WHERE',
            },
            # Case 2: FROM divergence (different table - will error)
            {
                'name': 'FROM Same, SELECT Different',
                'gold': 'SELECT name, age FROM users WHERE age > 25',
                'pred': 'SELECT name, dept FROM users WHERE age > 25',
                'expected_divergence': 'SELECT',
            },
            # Case 3: JOIN divergence
            {
                'name': 'JOIN Divergence',
                'gold': 'SELECT u.name FROM users u JOIN orders o ON u.id = o.user_id WHERE u.age > 25',
                'pred': 'SELECT u.name FROM users u JOIN orders o ON u.id = o.user_id WHERE u.age > 20',
                'expected_divergence': 'WHERE',
            },
            # Case 4: GROUP BY affects results
            {
                'name': 'GROUP BY Divergence',
                'gold': 'SELECT dept, COUNT(*) FROM users GROUP BY dept',
                'pred': 'SELECT dept, COUNT(*) FROM users WHERE age > 30 GROUP BY dept',
                'expected_divergence': 'WHERE',  # WHERE filters before GROUP BY
            },
            # Case 5: ORDER BY difference
            {
                'name': 'ORDER BY Divergence',
                'gold': 'SELECT name FROM users ORDER BY age',
                'pred': 'SELECT name FROM users ORDER BY name',
                'expected_divergence': 'ORDER_BY',
            },
        ]

        for tc in test_cases:
            print(f"\n[Test: {tc['name']}]")
            print(f"Gold: {tc['gold']}")
            print(f"Pred: {tc['pred']}")

            # Test find_divergence_point
            divergence_result = find_divergence_point(tc['pred'], tc['gold'], db_path)

            print(f"\nPartial Execution Analysis:")
            print(f"  Divergence Clause: {divergence_result['divergence_clause']}")
            print(f"  Expected: {tc['expected_divergence']}")
            print(f"  All Divergent Clauses: {divergence_result['all_divergent_clauses']}")

            # Show step-by-step results
            print(f"  Step Results:")
            for clause, info in divergence_result['step_results'].items():
                status = info.get('status', 'unknown')
                is_div = info.get('is_divergent', False)
                if status == 'compared':
                    print(f"    {clause}: rows({info['pred_row_count']} vs {info['gold_row_count']}) match={info['is_match']}")
                else:
                    print(f"    {clause}: {status} divergent={is_div}")

            # Test V4 combined analysis
            v4_result = find_causal_clauses_v4(tc['pred'], tc['gold'], db_path)
            print(f"\nV4 Combined Analysis:")
            print(f"  Causal Clauses: {v4_result['causal_clauses']}")
            print(f"  Divergence: {v4_result['divergence_clause']}")
            print(f"  Replacement Causal: {v4_result['replacement_causal']}")

            if divergence_result['divergence_clause'] == tc['expected_divergence']:
                print("  ✓ PASS")
            else:
                print("  ✗ FAIL")

            print("-" * 40)

    print("\n[V4 Test Complete]")


if __name__ == "__main__":
    test_causal_analyzer()
    print("\n" + "=" * 80 + "\n")
    test_partial_execution()
