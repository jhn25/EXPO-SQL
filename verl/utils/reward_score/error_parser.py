"""
Execution Error Parser (V4 Enhanced)

Parses SQL execution error messages to identify error location and type.
Used for targeted credit assignment on error-causing clauses.

V4 Enhancements:
- Find ALL clauses using the error token (not just the first one)
- Cascading penalty based on SQL execution order
"""

import re
from typing import Dict, List, Optional, Tuple, Set

try:
    from .clause_extractor import get_clause_positions, CLAUSE_TYPES
except ImportError:
    from clause_extractor import get_clause_positions, CLAUSE_TYPES


# SQL Execution Order (for cascading penalty)
# FROM -> JOIN -> WHERE -> GROUP BY -> HAVING -> SELECT -> ORDER BY -> LIMIT
SQL_EXEC_ORDER = ['FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'SELECT', 'ORDER_BY', 'LIMIT']


# SQLite error patterns
SQLITE_ERROR_PATTERNS = {
    # Syntax errors
    'syntax_error': [
        r'near "([^"]+)": syntax error',
        r'syntax error at or near "([^"]+)"',
        r'incomplete input',
    ],
    # Unknown column
    'unknown_column': [
        r'no such column: ([^\s]+)',
        r'Unknown column \'([^\']+)\'',
        r'column "([^"]+)" does not exist',
    ],
    # Unknown table
    'unknown_table': [
        r'no such table: ([^\s]+)',
        r'Table \'([^\']+)\' doesn\'t exist',
        r'relation "([^"]+)" does not exist',
    ],
    # Ambiguous column
    'ambiguous_column': [
        r'ambiguous column name: ([^\s]+)',
        r'Column \'([^\']+)\' in .* is ambiguous',
    ],
    # Missing/wrong function
    'unknown_function': [
        r'no such function: ([^\s]+)',
        r'function ([^\s(]+) does not exist',
    ],
    # Type mismatch
    'type_mismatch': [
        r'datatype mismatch',
        r'invalid input syntax for type',
    ],
    # Aggregate errors
    'aggregate_error': [
        r'misuse of aggregate function',
        r'aggregate functions are not allowed',
        r'must appear in the GROUP BY clause',
    ],
}

# Keywords that indicate which clause the error is in
CLAUSE_KEYWORDS = {
    'SELECT': ['SELECT', 'DISTINCT', 'AS'],
    'FROM': ['FROM'],
    'JOIN': ['JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER', 'CROSS', 'ON'],
    'WHERE': ['WHERE', 'AND', 'OR', 'IN', 'BETWEEN', 'LIKE', 'IS'],
    'GROUP_BY': ['GROUP', 'BY'],
    'HAVING': ['HAVING'],
    'ORDER_BY': ['ORDER', 'ASC', 'DESC'],
    'LIMIT': ['LIMIT', 'OFFSET'],
}


def parse_sqlite_error(error_msg: str) -> Dict:
    """
    Parse SQLite error message to extract error information.

    Args:
        error_msg: The error message string from SQLite

    Returns:
        Dictionary with:
            - error_type: Type of error (syntax_error, unknown_column, etc.)
            - error_token: The token/keyword that caused the error (if found)
            - raw_message: Original error message
    """
    error_msg = str(error_msg)
    result = {
        'error_type': 'unknown',
        'error_token': None,
        'raw_message': error_msg,
    }

    for error_type, patterns in SQLITE_ERROR_PATTERNS.items():
        for pattern in patterns:
            match = re.search(pattern, error_msg, re.IGNORECASE)
            if match:
                result['error_type'] = error_type
                if match.groups():
                    result['error_token'] = match.group(1)
                return result

    return result


def find_token_position(sql: str, token: str) -> Optional[int]:
    """
    Find the character position of a token in SQL string.

    Args:
        sql: SQL query string
        token: Token to find

    Returns:
        Character position or None if not found
    """
    if not token:
        return None

    # Try exact match first (case-insensitive)
    sql_upper = sql.upper()
    token_upper = token.upper()

    # Try to find as whole word
    pattern = r'\b' + re.escape(token_upper) + r'\b'
    match = re.search(pattern, sql_upper)
    if match:
        return match.start()

    # Fallback: simple find
    pos = sql_upper.find(token_upper)
    return pos if pos >= 0 else None


def find_error_clause(error_info: Dict, sql: str) -> Optional[str]:
    """
    Determine which clause caused the error based on error information.

    Args:
        error_info: Error info from parse_sqlite_error()
        sql: The SQL query that caused the error

    Returns:
        Clause type (SELECT, FROM, WHERE, etc.) or None
    """
    error_type = error_info.get('error_type', 'unknown')
    error_token = error_info.get('error_token')

    # 1. If we have an error token, find its position and determine clause
    if error_token:
        token_pos = find_token_position(sql, error_token)
        if token_pos is not None:
            clause_positions = get_clause_positions(sql)

            # Find which clause contains this position
            for clause_type, (start, end) in clause_positions.items():
                if start <= token_pos < end:
                    return clause_type

    # 2. Use error type to guess clause
    error_type_to_clause = {
        'unknown_table': 'FROM',
        'aggregate_error': 'SELECT',  # or GROUP_BY/HAVING
    }

    if error_type in error_type_to_clause:
        return error_type_to_clause[error_type]

    # 3. For unknown_column, try to find where the column is used
    if error_type == 'unknown_column' and error_token:
        clause_positions = get_clause_positions(sql)
        sql_upper = sql.upper()
        token_upper = error_token.upper()

        # Check each clause for the column
        for clause_type in ['SELECT', 'WHERE', 'GROUP_BY', 'HAVING', 'ORDER_BY', 'JOIN']:
            if clause_type in clause_positions:
                start, end = clause_positions[clause_type]
                clause_text = sql_upper[start:end]
                if token_upper in clause_text:
                    return clause_type

    return None


def get_error_clause_positions(
    error_info: Dict,
    sql: str
) -> List[Tuple[str, int, int]]:
    """
    Get the token positions of the error-causing clause.

    Args:
        error_info: Error info from parse_sqlite_error()
        sql: The SQL query

    Returns:
        List of (clause_type, start, end) tuples
    """
    error_clause = find_error_clause(error_info, sql)

    if not error_clause:
        return []

    clause_positions = get_clause_positions(sql)

    if error_clause in clause_positions:
        start, end = clause_positions[error_clause]
        return [(error_clause, start, end)]

    return []


def analyze_execution_error(
    error_msg: str,
    sql: str
) -> Dict:
    """
    Full analysis of an execution error.

    Args:
        error_msg: Error message from SQL execution
        sql: The SQL query that caused the error

    Returns:
        Dictionary with full error analysis:
            - error_type: Type of error
            - error_token: Token that caused error
            - error_clause: Which clause caused the error (primary)
            - error_positions: Character positions of error clause
    """
    error_info = parse_sqlite_error(error_msg)
    error_clause = find_error_clause(error_info, sql)
    error_positions = get_error_clause_positions(error_info, sql)

    return {
        'error_type': error_info['error_type'],
        'error_token': error_info['error_token'],
        'error_clause': error_clause,
        'error_positions': error_positions,
        'raw_message': error_info['raw_message'],
    }


# ============================================================================
# V4 Enhanced: Multi-clause Error Analysis
# ============================================================================

def find_all_clauses_using_token(sql: str, token: str) -> List[str]:
    """
    Find ALL clauses that use the given token.

    Args:
        sql: SQL query string
        token: The error token to search for

    Returns:
        List of clause types that contain the token
    """
    if not token:
        return []

    clause_positions = get_clause_positions(sql)
    sql_upper = sql.upper()
    token_upper = token.upper()

    # Build pattern to match token as whole word
    pattern = r'\b' + re.escape(token_upper) + r'\b'

    clauses_with_token = []

    for clause_type, (start, end) in clause_positions.items():
        clause_text = sql_upper[start:end]
        if re.search(pattern, clause_text):
            clauses_with_token.append(clause_type)

    return clauses_with_token


def get_cascading_clauses(primary_clause: str, available_clauses: List[str]) -> List[str]:
    """
    Get clauses that depend on the primary clause (execution order based).

    In SQL execution order: FROM -> JOIN -> WHERE -> GROUP BY -> HAVING -> SELECT -> ORDER BY -> LIMIT
    If FROM has error, everything after it is affected.

    Args:
        primary_clause: The clause where error originated
        available_clauses: List of clauses present in the SQL

    Returns:
        List of clauses that are affected (including primary)
    """
    if primary_clause not in SQL_EXEC_ORDER:
        return [primary_clause] if primary_clause else []

    primary_idx = SQL_EXEC_ORDER.index(primary_clause)

    # All clauses at or after primary in execution order
    affected = []
    for clause in available_clauses:
        if clause in SQL_EXEC_ORDER:
            clause_idx = SQL_EXEC_ORDER.index(clause)
            if clause_idx >= primary_idx:
                affected.append(clause)
        else:
            # Unknown clause, include if it's the primary
            if clause == primary_clause:
                affected.append(clause)

    return affected


def analyze_execution_error_v4(
    error_msg: str,
    sql: str
) -> Dict:
    """
    V4 Enhanced: Full analysis of an execution error.

    Only penalizes clauses that actually contain the error token.
    No cascading - each clause is evaluated independently.

    Args:
        error_msg: Error message from SQL execution
        sql: The SQL query that caused the error

    Returns:
        Dictionary with:
            - error_type: Type of error
            - error_token: Token that caused error
            - primary_clause: First clause where error was detected
            - token_clauses: All clauses using the error token
            - penalty_clauses: Clauses to penalize (only those with error token)
    """
    error_info = parse_sqlite_error(error_msg)
    error_type = error_info['error_type']
    error_token = error_info['error_token']

    clause_positions = get_clause_positions(sql)
    available_clauses = list(clause_positions.keys())

    # Find primary clause (where error was first detected)
    primary_clause = find_error_clause(error_info, sql)

    # Find all clauses using the error token
    token_clauses = []
    if error_token:
        token_clauses = find_all_clauses_using_token(sql, error_token)

    # Penalty clauses = only clauses that contain the error token
    # No cascading - if a clause doesn't have the error token, it's not penalized
    if token_clauses:
        penalty_clauses = token_clauses
    elif primary_clause:
        # Fallback: if no token found but we know the clause, use that
        penalty_clauses = [primary_clause]
    else:
        # Last resort: can't identify error location, penalize all
        penalty_clauses = available_clauses

    # Sort by execution order for consistency
    penalty_clauses_sorted = []
    for clause in SQL_EXEC_ORDER:
        if clause in penalty_clauses:
            penalty_clauses_sorted.append(clause)
    # Add any clauses not in exec order
    for clause in penalty_clauses:
        if clause not in penalty_clauses_sorted:
            penalty_clauses_sorted.append(clause)

    return {
        'error_type': error_type,
        'error_token': error_token,
        'primary_clause': primary_clause,
        'token_clauses': token_clauses,
        'penalty_clauses': penalty_clauses_sorted,
        'raw_message': error_info['raw_message'],
    }


# ============================================================================
# V4-5: Backward Tracing for Error Root Cause
# ============================================================================

import sqlite3


def extract_alias_mapping(sql: str) -> Dict[str, str]:
    """
    Extract alias -> table mapping from SQL.

    Examples:
        "FROM users AS T1" -> {'T1': 'users'}
        "FROM users T1" -> {'T1': 'users'}
        "JOIN orders AS T2" -> {'T2': 'orders'}

    Returns:
        Dict mapping alias to table name
    """
    alias_map = {}
    sql_upper = sql.upper()

    # Pattern 1: table AS alias
    pattern1 = r'\b(\w+)\s+AS\s+(\w+)\b'
    for match in re.finditer(pattern1, sql_upper):
        table, alias = match.group(1), match.group(2)
        # Skip SQL keywords
        if table not in ['SELECT', 'FROM', 'WHERE', 'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER', 'GROUP', 'ORDER', 'HAVING']:
            alias_map[alias] = table

    # Pattern 2: table alias (without AS) - after FROM or JOIN
    pattern2 = r'(?:FROM|JOIN)\s+(\w+)\s+(\w+)(?:\s+(?:ON|WHERE|JOIN|LEFT|RIGHT|INNER|GROUP|ORDER|LIMIT|$))'
    for match in re.finditer(pattern2, sql_upper):
        table, alias = match.group(1), match.group(2)
        if alias not in ['ON', 'WHERE', 'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER', 'AS', 'GROUP', 'ORDER', 'HAVING', 'LIMIT']:
            if alias not in alias_map:
                alias_map[alias] = table

    return alias_map


def get_table_columns(db_path: str, table_name: str) -> List[str]:
    """
    Get column names from a table in the database.

    Args:
        db_path: Path to SQLite database
        table_name: Name of the table

    Returns:
        List of column names (lowercase)
    """
    try:
        conn = sqlite3.connect(db_path, timeout=5)
        cursor = conn.cursor()
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = [row[1].lower() for row in cursor.fetchall()]
        conn.close()
        return columns
    except Exception:
        return []


def get_all_tables(db_path: str) -> List[str]:
    """
    Get all table names from the database.

    Args:
        db_path: Path to SQLite database

    Returns:
        List of table names (lowercase)
    """
    try:
        conn = sqlite3.connect(db_path, timeout=5)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0].lower() for row in cursor.fetchall()]
        conn.close()
        return tables
    except Exception:
        return []


def trace_column_error(
    error_token: str,
    sql: str,
    db_path: str
) -> Tuple[List[str], str]:
    """
    Trace the root cause of an unknown column error.

    Logic:
    1. Parse error token (e.g., "T2.name" -> alias="T2", column="name")
    2. Check if alias is defined in FROM/JOIN
    3. If alias exists, check if that table has the column
    4. Determine root cause clause

    Args:
        error_token: The column that caused the error (e.g., "T2.name" or "name")
        sql: The SQL query
        db_path: Path to the database

    Returns:
        (penalty_clauses, reason)
    """
    if not error_token:
        return [], "no_token"

    # Parse error token
    if '.' in error_token:
        alias, column = error_token.split('.', 1)
    else:
        alias, column = None, error_token

    alias_map = extract_alias_mapping(sql)

    # Case 1: Alias used but not defined
    if alias and alias.upper() not in alias_map:
        token_clauses = find_all_clauses_using_token(sql, error_token)
        penalty = list(set(['FROM', 'JOIN'] + token_clauses))
        return penalty, f"alias_not_defined:{alias}"

    # Case 2: Alias exists, check if table has the column
    if alias and db_path:
        table_name = alias_map.get(alias.upper(), '')
        if table_name:
            table_columns = get_table_columns(db_path, table_name)

            if table_columns:  # Successfully got schema
                if column.lower() not in table_columns:
                    # Table doesn't have this column -> wrong table + clauses using this token
                    token_clauses = find_all_clauses_using_token(sql, error_token)
                    penalty = list(set(['FROM', 'JOIN'] + token_clauses))
                    return penalty, f"wrong_table:{table_name}_has_no_{column}"
                else:
                    # Table has the column but still error -> might be other issue
                    # Check which clauses use this token
                    token_clauses = find_all_clauses_using_token(sql, error_token)
                    if token_clauses:
                        return token_clauses, f"column_exists_but_error_in_usage"

    # Case 3: No alias, just column name - check all tables
    if not alias and db_path:
        all_tables = get_all_tables(db_path)
        tables_with_column = []

        for table in all_tables:
            columns = get_table_columns(db_path, table)
            if column.lower() in columns:
                tables_with_column.append(table)

        if not tables_with_column:
            # Column doesn't exist in any table - typo in column name
            # Penalize clauses that use this token
            token_clauses = find_all_clauses_using_token(sql, error_token)
            return token_clauses if token_clauses else ['SELECT', 'WHERE'], f"column_not_in_any_table:{column}"

        # Column exists in some tables but not joined properly
        token_clauses = find_all_clauses_using_token(sql, error_token)
        penalty = list(set(['FROM', 'JOIN'] + token_clauses))
        return penalty, f"table_not_joined:{column}_exists_in_{tables_with_column}"

    # Fallback: penalize clauses using the token
    token_clauses = find_all_clauses_using_token(sql, error_token)
    return token_clauses if token_clauses else [], "fallback"


def trace_table_error(
    error_token: str,
    sql: str,
    db_path: str
) -> Tuple[List[str], str]:
    """
    Trace the root cause of an unknown table error.

    Args:
        error_token: The table name that caused the error
        sql: The SQL query
        db_path: Path to the database

    Returns:
        (penalty_clauses, reason)
    """
    # Unknown table is always FROM/JOIN's fault
    return ['FROM', 'JOIN'], f"unknown_table:{error_token}"


def analyze_execution_error_v45(
    error_msg: str,
    sql: str,
    db_path: str = None
) -> Dict:
    """
    V4-5: Error analysis with backward tracing.

    Key improvement: For unknown_column errors, traces back to find
    if the root cause is in FROM/JOIN (wrong table selection) rather
    than just penalizing where the column is used.

    Args:
        error_msg: Error message from SQL execution
        sql: The SQL query that caused the error
        db_path: Path to the database (for schema lookup)

    Returns:
        Dictionary with:
            - error_type: Type of error
            - error_token: Token that caused error
            - primary_clause: First clause where error was detected
            - penalty_clauses: Clauses to penalize (root cause based)
            - trace_reason: Explanation of why these clauses were selected
    """
    error_info = parse_sqlite_error(error_msg)
    error_type = error_info['error_type']
    error_token = error_info['error_token']

    clause_positions = get_clause_positions(sql)
    available_clauses = list(clause_positions.keys())

    # Find primary clause (where error was detected in SQL text)
    primary_clause = find_error_clause(error_info, sql)

    # Backward tracing based on error type
    penalty_clauses = []
    trace_reason = ""

    if error_type == 'unknown_column' and error_token:
        penalty_clauses, trace_reason = trace_column_error(error_token, sql, db_path)

    elif error_type == 'unknown_table' and error_token:
        penalty_clauses, trace_reason = trace_table_error(error_token, sql, db_path)

    elif error_type == 'ambiguous_column' and error_token:
        # Ambiguous column -> need to qualify with alias -> could be SELECT or WHERE
        # Also FROM/JOIN if tables with same column are joined
        token_clauses = find_all_clauses_using_token(sql, error_token)
        penalty_clauses = token_clauses + ['FROM', 'JOIN'] if token_clauses else ['FROM', 'JOIN']
        penalty_clauses = list(set(penalty_clauses))  # dedupe
        trace_reason = f"ambiguous_column:{error_token}"

    elif error_type == 'aggregate_error':
        # Aggregate error -> SELECT or GROUP BY
        penalty_clauses = ['SELECT', 'GROUP_BY']
        trace_reason = "aggregate_misuse"

    elif error_type == 'syntax_error' and error_token:
        # Syntax error -> penalize clause containing the token
        token_clauses = find_all_clauses_using_token(sql, error_token)
        penalty_clauses = token_clauses if token_clauses else []
        trace_reason = f"syntax_error_at:{error_token}"

    else:
        # Fallback: use token-based detection like V4
        if error_token:
            penalty_clauses = find_all_clauses_using_token(sql, error_token)
        trace_reason = "fallback_token_based"

    # Filter to only available clauses
    penalty_clauses = [c for c in penalty_clauses if c in available_clauses]

    # If still empty, use primary clause or fallback to all
    if not penalty_clauses:
        if primary_clause and primary_clause in available_clauses:
            penalty_clauses = [primary_clause]
            trace_reason = f"fallback_primary_clause:{primary_clause}"
        else:
            penalty_clauses = available_clauses
            trace_reason = "fallback_all_clauses"

    # Sort by execution order for consistency
    penalty_clauses_sorted = []
    for clause in SQL_EXEC_ORDER:
        if clause in penalty_clauses:
            penalty_clauses_sorted.append(clause)
    for clause in penalty_clauses:
        if clause not in penalty_clauses_sorted:
            penalty_clauses_sorted.append(clause)

    return {
        'error_type': error_type,
        'error_token': error_token,
        'primary_clause': primary_clause,
        'penalty_clauses': penalty_clauses_sorted,
        'trace_reason': trace_reason,
        'raw_message': error_info['raw_message'],
    }


# ============================================================================
# Test Function
# ============================================================================

def test_error_parser_v45():
    """Test the V4-5 error parser with backward tracing."""

    print("=" * 80)
    print(" V4-5 Error Parser Test (Backward Tracing) ")
    print("=" * 80)

    # Test case: T2.name error when T2 is aliased to wrong table
    sql = "SELECT T1.id, T2.name FROM users AS T1 JOIN orders AS T2 ON T1.id = T2.user_id WHERE T2.name = 'test'"
    error_msg = "no such column: T2.name"

    print(f"\n[Test 1: Column not in aliased table]")
    print(f"SQL: {sql}")
    print(f"Error: {error_msg}")

    # Without db_path, should fallback to token-based
    result = analyze_execution_error_v45(error_msg, sql, db_path=None)
    print(f"\nResult (no db):")
    print(f"  Penalty clauses: {result['penalty_clauses']}")
    print(f"  Trace reason: {result['trace_reason']}")

    print("\n" + "=" * 80)


def test_error_parser():
    """Test the error parser with various error messages."""

    test_cases = [
        # Syntax error
        (
            'near "WEHRE": syntax error',
            'SELECT name FROM users WEHRE age > 20',
            'syntax_error',
            'WEHRE',
        ),
        # Unknown column
        (
            'no such column: usr_name',
            'SELECT usr_name FROM users WHERE age > 20',
            'unknown_column',
            'usr_name',
        ),
        # Unknown table
        (
            'no such table: userss',
            'SELECT name FROM userss WHERE age > 20',
            'unknown_table',
            'userss',
        ),
        # Ambiguous column
        (
            'ambiguous column name: id',
            'SELECT id FROM users u JOIN orders o ON u.id = o.user_id',
            'ambiguous_column',
            'id',
        ),
    ]

    print("=" * 80)
    print(" Error Parser Test ")
    print("=" * 80)

    for error_msg, sql, expected_type, expected_token in test_cases:
        print(f"\n[Test]")
        print(f"Error: {error_msg}")
        print(f"SQL: {sql}")

        result = analyze_execution_error(error_msg, sql)

        print(f"\nAnalysis:")
        print(f"  Error Type: {result['error_type']} (expected: {expected_type})")
        print(f"  Error Token: {result['error_token']} (expected: {expected_token})")
        print(f"  Error Clause: {result['error_clause']}")
        print(f"  Error Positions: {result['error_positions']}")

        # Validate
        assert result['error_type'] == expected_type, f"Type mismatch!"
        assert result['error_token'] == expected_token, f"Token mismatch!"

        print("  ✓ PASS")
        print("-" * 40)

    print("\n[All Tests Passed]")


if __name__ == "__main__":
    test_error_parser()
