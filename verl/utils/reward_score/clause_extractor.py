"""
SQL Clause Extractor

Extracts clause elements from SQL using sqlparse.
Supports all CLAUSE_TYPES for credit assignment.
"""

import re
from typing import Dict, List, Optional, Set, Tuple, Any
from collections import defaultdict

try:
    import sqlparse
    from sqlparse.sql import (
        IdentifierList, Identifier, Where, Parenthesis,
        Function, Operation, Comparison, Token, Case
    )
    from sqlparse.tokens import Keyword, DML, Punctuation, Name
    HAS_SQLPARSE = True
except ImportError:
    HAS_SQLPARSE = False
    print("[Warning] sqlparse not installed.")


CLAUSE_TYPES = [
    "SELECT",      # 0
    "FROM",        # 1
    "JOIN",        # 2
    "WHERE",       # 3
    "GROUP_BY",    # 4
    "HAVING",      # 5
    "ORDER_BY",    # 6
    "LIMIT",       # 7
    "CTE",         # 8
    "SUBQUERY",    # 9
    "UNION",       # 10
    "NONE",        # 11
]

# Clause name normalization mapping
# Maps various representations to canonical form (GROUP_BY, ORDER_BY)
CLAUSE_NAME_ALIASES = {
    # GROUP BY variants
    "GROUPBY": "GROUP_BY",
    "GROUP BY": "GROUP_BY",
    "GROUP_BY": "GROUP_BY",
    # ORDER BY variants
    "ORDERBY": "ORDER_BY",
    "ORDER BY": "ORDER_BY",
    "ORDER_BY": "ORDER_BY",
    # JOIN variants
    "INNER JOIN": "JOIN",
    "LEFT JOIN": "JOIN",
    "RIGHT JOIN": "JOIN",
    "FULL JOIN": "JOIN",
    "CROSS JOIN": "JOIN",
    # Others are identity
    "SELECT": "SELECT",
    "FROM": "FROM",
    "JOIN": "JOIN",
    "WHERE": "WHERE",
    "HAVING": "HAVING",
    "LIMIT": "LIMIT",
    "CTE": "CTE",
    "SUBQUERY": "SUBQUERY",
    "UNION": "UNION",
    "BASE": "BASE",  # For ablation
}


def normalize_clause_name(clause: str) -> str:
    """
    Normalize clause name to canonical form.

    Examples:
        "GROUPBY" -> "GROUP_BY"
        "GROUP BY" -> "GROUP_BY"
        "ORDERBY" -> "ORDER_BY"
        "INNER JOIN" -> "JOIN"
    """
    if not clause:
        return clause
    clause_upper = clause.upper().strip()
    return CLAUSE_NAME_ALIASES.get(clause_upper, clause_upper)


def normalize_element(element: str) -> str:
    """Normalize SQL element for comparison."""
    if element is None:
        return ""
    # Uppercase, remove extra spaces
    normalized = re.sub(r'\s+', ' ', str(element).upper().strip())
    # Remove surrounding quotes
    normalized = normalized.strip('"\'`')
    return normalized


def extract_identifiers(token) -> List[str]:
    """Extract identifiers from a token."""
    identifiers = []

    if isinstance(token, IdentifierList):
        for identifier in token.get_identifiers():
            identifiers.append(normalize_element(str(identifier)))
    elif isinstance(token, Identifier):
        identifiers.append(normalize_element(str(token)))
    elif token is not None:
        identifiers.append(normalize_element(str(token)))

    return identifiers


def extract_select_elements(parsed) -> List[str]:
    """Extract SELECT clause elements."""
    elements = []

    select_seen = False
    for token in parsed.tokens:
        if token.ttype is DML and token.value.upper() == 'SELECT':
            select_seen = True
            continue

        if select_seen:
            # Stop at FROM or other keywords
            if token.ttype is Keyword and token.value.upper() in ('FROM', 'INTO'):
                break

            # Skip DISTINCT, ALL
            if token.ttype is Keyword and token.value.upper() in ('DISTINCT', 'ALL'):
                elements.append(f"MODIFIER:{token.value.upper()}")
                continue

            # Extract identifiers
            if isinstance(token, (IdentifierList, Identifier)):
                elements.extend(extract_identifiers(token))
            elif token.ttype not in (Punctuation, None) or isinstance(token, Function):
                val = normalize_element(str(token))
                if val and val not in (',', ''):
                    elements.append(val)

    return elements


def extract_from_elements(parsed) -> List[str]:
    """Extract FROM clause elements (tables only, not joins)."""
    elements = []
    sql_str = str(parsed).upper()

    # Use regex to extract FROM clause content more reliably
    from_match = re.search(
        r'\bFROM\s+(.*?)(?=\s+WHERE\b|\s+LEFT\b|\s+RIGHT\b|\s+INNER\b|\s+OUTER\b|\s+CROSS\b|\s+NATURAL\b|\s+JOIN\b|\s+GROUP\s+BY\b|\s+ORDER\s+BY\b|\s+HAVING\b|\s+LIMIT\b|\s+UNION\b|\s+INTERSECT\b|\s+EXCEPT\b|\s*$)',
        sql_str,
        re.IGNORECASE | re.DOTALL
    )

    if from_match:
        from_content = from_match.group(1).strip()
        # Split by comma for multiple tables
        tables = re.split(r'\s*,\s*', from_content)
        for table in tables:
            table = normalize_element(table)
            if table and not table.startswith('('):
                elements.append(table)
            elif table.startswith('('):
                elements.append(f"SUBQUERY:{table[:50]}")

    return elements


def extract_join_elements(parsed) -> List[str]:
    """Extract JOIN clause elements."""
    elements = []
    sql_str = str(parsed).upper()

    # Pattern for different JOIN types
    join_pattern = r'(LEFT\s+OUTER\s+JOIN|RIGHT\s+OUTER\s+JOIN|FULL\s+OUTER\s+JOIN|LEFT\s+JOIN|RIGHT\s+JOIN|INNER\s+JOIN|OUTER\s+JOIN|CROSS\s+JOIN|NATURAL\s+JOIN|JOIN)\s+(\w+(?:\s+(?:AS\s+)?\w+)?)\s*(?:ON\s+([^WHERE|GROUP|ORDER|LEFT|RIGHT|INNER|JOIN]+))?'

    matches = re.finditer(join_pattern, sql_str, re.IGNORECASE | re.DOTALL)
    for match in matches:
        join_type = normalize_element(match.group(1))
        table = normalize_element(match.group(2))
        condition = normalize_element(match.group(3)) if match.group(3) else ""

        element = f"{join_type}:{table}"
        if condition:
            element += f":{condition[:50]}"
        elements.append(element)

    return elements


def extract_where_elements(parsed) -> List[str]:
    """Extract WHERE clause elements."""
    elements = []

    for token in parsed.tokens:
        if isinstance(token, Where):
            # Extract conditions from WHERE clause
            where_str = str(token)
            # Remove "WHERE" keyword
            where_content = re.sub(r'^\s*WHERE\s+', '', where_str, flags=re.IGNORECASE)

            # Split by AND/OR to get individual conditions
            conditions = re.split(r'\s+AND\s+|\s+OR\s+', where_content, flags=re.IGNORECASE)
            for cond in conditions:
                cond = normalize_element(cond)
                if cond:
                    elements.append(cond)
            break

    return elements


def extract_group_by_elements(parsed) -> List[str]:
    """Extract GROUP BY clause elements."""
    elements = []
    sql_str = str(parsed).upper()

    # Find GROUP BY clause
    group_match = re.search(
        r'GROUP\s+BY\s+(.*?)(?=\s+HAVING|\s+ORDER|\s+LIMIT|\s+UNION|\s+INTERSECT|\s+EXCEPT|\s*$|\s*\))',
        sql_str,
        re.IGNORECASE | re.DOTALL
    )

    if group_match:
        group_content = group_match.group(1)
        # Split by comma
        cols = re.split(r'\s*,\s*', group_content)
        for col in cols:
            col = normalize_element(col)
            if col:
                elements.append(col)

    return elements


def extract_having_elements(parsed) -> List[str]:
    """Extract HAVING clause elements."""
    elements = []
    sql_str = str(parsed).upper()

    # Find HAVING clause - need to handle parentheses in aggregations
    having_match = re.search(
        r'\bHAVING\s+(.*?)(?=\s+ORDER\s+BY\b|\s+LIMIT\b|\s+UNION\b|\s+INTERSECT\b|\s+EXCEPT\b|\s*$)',
        sql_str,
        re.IGNORECASE | re.DOTALL
    )

    if having_match:
        having_content = having_match.group(1).strip()
        # Split by AND/OR but be careful with parentheses
        # Simple approach: split and rejoin if parentheses don't match
        conditions = re.split(r'\s+AND\s+|\s+OR\s+', having_content, flags=re.IGNORECASE)
        for cond in conditions:
            cond = normalize_element(cond)
            if cond:
                elements.append(cond)

    return elements


def extract_order_by_elements(parsed) -> List[str]:
    """Extract ORDER BY clause elements."""
    elements = []
    sql_str = str(parsed).upper()

    # Find ORDER BY clause
    order_match = re.search(
        r'ORDER\s+BY\s+(.*?)(?=\s+LIMIT|\s+UNION|\s+INTERSECT|\s+EXCEPT|\s*$|\s*\))',
        sql_str,
        re.IGNORECASE | re.DOTALL
    )

    if order_match:
        order_content = order_match.group(1)
        # Split by comma
        items = re.split(r'\s*,\s*', order_content)
        for i, item in enumerate(items):
            item = normalize_element(item)
            if item:
                # Keep position for ORDER BY (order matters)
                elements.append(f"{i}:{item}")

    return elements


def extract_limit_elements(parsed) -> List[str]:
    """Extract LIMIT clause elements."""
    elements = []
    sql_str = str(parsed).upper()

    # Find LIMIT clause
    limit_match = re.search(
        r'LIMIT\s+(\d+)(?:\s*,\s*(\d+)|\s+OFFSET\s+(\d+))?',
        sql_str,
        re.IGNORECASE
    )

    if limit_match:
        limit_val = limit_match.group(1)
        elements.append(f"LIMIT:{limit_val}")

        if limit_match.group(2):
            elements.append(f"OFFSET:{limit_match.group(2)}")
        elif limit_match.group(3):
            elements.append(f"OFFSET:{limit_match.group(3)}")

    # Also check for FETCH FIRST / TOP
    fetch_match = re.search(r'FETCH\s+(?:FIRST|NEXT)\s+(\d+)', sql_str, re.IGNORECASE)
    if fetch_match:
        elements.append(f"LIMIT:{fetch_match.group(1)}")

    top_match = re.search(r'SELECT\s+TOP\s+(\d+)', sql_str, re.IGNORECASE)
    if top_match:
        elements.append(f"LIMIT:{top_match.group(1)}")

    return elements


def extract_cte_elements(parsed) -> List[str]:
    """Extract CTE (WITH clause) elements."""
    elements = []
    sql_str = str(parsed)

    # Find WITH clause
    cte_match = re.search(
        r'WITH\s+(.*?)\s+(?=SELECT)',
        sql_str,
        re.IGNORECASE | re.DOTALL
    )

    if cte_match:
        cte_content = cte_match.group(1)
        # Find CTE names
        cte_names = re.findall(r'(\w+)\s+AS\s*\(', cte_content, re.IGNORECASE)
        for name in cte_names:
            elements.append(f"CTE:{normalize_element(name)}")

        # Also extract the CTE query (simplified)
        cte_queries = re.findall(r'(\w+)\s+AS\s*\((.*?)\)(?:\s*,|\s*SELECT)', cte_content, re.IGNORECASE | re.DOTALL)
        for name, query in cte_queries:
            elements.append(f"CTE_QUERY:{normalize_element(name)}:{normalize_element(query)[:50]}")

    return elements


def extract_subquery_elements(parsed) -> List[str]:
    """Extract SUBQUERY elements."""
    elements = []
    sql_str = str(parsed)

    # Find subqueries (SELECT inside parentheses)
    # This is simplified - real implementation would need recursive parsing
    subquery_pattern = r'\(\s*(SELECT\s+.*?)\s*\)'
    matches = re.finditer(subquery_pattern, sql_str, re.IGNORECASE | re.DOTALL)

    for i, match in enumerate(matches):
        subquery = normalize_element(match.group(1))
        elements.append(f"SUBQUERY_{i}:{subquery[:100]}")

    return elements


def extract_union_elements(parsed) -> List[str]:
    """Extract UNION/INTERSECT/EXCEPT elements."""
    elements = []
    sql_str = str(parsed).upper()

    # Find set operations
    set_ops = re.findall(r'(UNION\s+ALL|UNION|INTERSECT|EXCEPT)', sql_str, re.IGNORECASE)
    for i, op in enumerate(set_ops):
        elements.append(f"{normalize_element(op)}_{i}")

    return elements


def extract_clauses(sql: str) -> Dict[str, List[str]]:
    """
    Extract all clause elements from SQL.

    Args:
        sql: SQL query string

    Returns:
        Dictionary mapping clause type to list of elements
    """
    if not HAS_SQLPARSE:
        return {clause: [] for clause in CLAUSE_TYPES}

    clauses = {clause: [] for clause in CLAUSE_TYPES}

    try:
        # Parse SQL
        parsed_statements = sqlparse.parse(sql)
        if not parsed_statements:
            return clauses

        parsed = parsed_statements[0]

        # Extract each clause type
        clauses['SELECT'] = extract_select_elements(parsed)
        clauses['FROM'] = extract_from_elements(parsed)
        clauses['JOIN'] = extract_join_elements(parsed)
        clauses['WHERE'] = extract_where_elements(parsed)
        clauses['GROUP_BY'] = extract_group_by_elements(parsed)
        clauses['HAVING'] = extract_having_elements(parsed)
        clauses['ORDER_BY'] = extract_order_by_elements(parsed)
        clauses['LIMIT'] = extract_limit_elements(parsed)
        clauses['CTE'] = extract_cte_elements(parsed)
        clauses['SUBQUERY'] = extract_subquery_elements(parsed)
        clauses['UNION'] = extract_union_elements(parsed)

    except Exception as e:
        print(f"[Clause Extractor Error]: {e}")

    return clauses


def get_clause_positions(sql: str) -> Dict[str, Tuple[int, int]]:
    """
    Get character positions of each clause in SQL string.

    Args:
        sql: SQL query string

    Returns:
        Dictionary mapping clause type to (start, end) character positions
    """
    positions = {}
    sql_upper = sql.upper()

    # Define clause patterns and their search order
    clause_patterns = [
        ('CTE', r'\bWITH\b'),
        ('SELECT', r'\bSELECT\b'),
        ('FROM', r'\bFROM\b'),
        ('JOIN', r'\b(?:LEFT|RIGHT|INNER|OUTER|CROSS|NATURAL)?\s*JOIN\b'),
        ('WHERE', r'\bWHERE\b'),
        ('GROUP_BY', r'\bGROUP\s+BY\b'),
        ('HAVING', r'\bHAVING\b'),
        ('ORDER_BY', r'\bORDER\s+BY\b'),
        ('LIMIT', r'\bLIMIT\b|\bFETCH\s+(?:FIRST|NEXT)\b|\bTOP\b'),
        ('UNION', r'\bUNION\b|\bINTERSECT\b|\bEXCEPT\b'),
    ]

    for clause_type, pattern in clause_patterns:
        match = re.search(pattern, sql_upper)
        if match:
            start = match.start()

            # Find end position (next clause or end of string)
            end = len(sql)
            for other_type, other_pattern in clause_patterns:
                if other_type == clause_type:
                    continue
                other_match = re.search(other_pattern, sql_upper[start + 1:])
                if other_match:
                    potential_end = start + 1 + other_match.start()
                    if potential_end < end:
                        end = potential_end

            positions[clause_type] = (start, end)

    return positions


# ============================================================================
# AST Structure Comparison
# ============================================================================

def get_clause_structure(sql: str) -> Dict[str, bool]:
    """
    Get the structure of SQL (which clauses exist).

    Returns:
        Dictionary mapping clause type to whether it exists
    """
    clauses = extract_clauses(sql)
    structure = {}

    for clause_type in ['SELECT', 'FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'ORDER_BY', 'LIMIT', 'CTE', 'SUBQUERY', 'UNION']:
        # Clause exists if it has any elements
        structure[clause_type] = len(clauses.get(clause_type, [])) > 0

    return structure


def compare_sql_structure(pred_sql: str, gold_sql: str) -> Tuple[bool, Dict[str, str]]:
    """
    Compare AST structure of pred and gold SQL.

    Returns:
        (is_same_structure, diff_details)
        - is_same_structure: True if both have same clause structure
        - diff_details: {clause_type: 'pred_only' | 'gold_only' | 'both' | 'neither'}
    """
    pred_structure = get_clause_structure(pred_sql)
    gold_structure = get_clause_structure(gold_sql)

    diff_details = {}
    is_same = True

    for clause_type in pred_structure.keys():
        pred_has = pred_structure[clause_type]
        gold_has = gold_structure[clause_type]

        if pred_has and gold_has:
            diff_details[clause_type] = 'both'
        elif pred_has and not gold_has:
            diff_details[clause_type] = 'pred_only'
            is_same = False
        elif not pred_has and gold_has:
            diff_details[clause_type] = 'gold_only'
            is_same = False
        else:
            diff_details[clause_type] = 'neither'

    return is_same, diff_details


def find_different_clauses(pred_sql: str, gold_sql: str) -> Tuple[Optional[List[str]], Dict]:
    """
    Find clauses that are different between pred and gold SQL.

    Only compares if structure is the same.

    Returns:
        (different_clauses, details)
        - different_clauses: List of clause types that differ, or None if structure differs
        - details: Comparison details
    """
    # First check structure
    is_same_structure, structure_diff = compare_sql_structure(pred_sql, gold_sql)

    details = {
        'is_same_structure': is_same_structure,
        'structure_diff': structure_diff,
        'clause_diffs': {},
    }

    if not is_same_structure:
        # Structure differs - can't do clause-level comparison
        # Still add clause info for debugging
        pred_clauses = extract_clauses(pred_sql)
        gold_clauses = extract_clauses(gold_sql)
        details['pred_clauses'] = {k: v for k, v in pred_clauses.items() if v}
        details['gold_clauses'] = {k: v for k, v in gold_clauses.items() if v}
        return None, details

    # Structure is same - compare each clause's content
    pred_clauses = extract_clauses(pred_sql)
    gold_clauses = extract_clauses(gold_sql)

    # Add clause info to details for debugging
    details['pred_clauses'] = {k: v for k, v in pred_clauses.items() if v}
    details['gold_clauses'] = {k: v for k, v in gold_clauses.items() if v}

    different_clauses = []

    for clause_type in ['SELECT', 'FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'ORDER_BY', 'LIMIT']:
        pred_elements = set(pred_clauses.get(clause_type, []))
        gold_elements = set(gold_clauses.get(clause_type, []))

        # Skip if neither has this clause
        if not pred_elements and not gold_elements:
            continue

        # Compare elements
        if pred_elements != gold_elements:
            different_clauses.append(clause_type)
            details['clause_diffs'][clause_type] = {
                'pred': list(pred_elements),
                'gold': list(gold_elements),
                'pred_only': list(pred_elements - gold_elements),
                'gold_only': list(gold_elements - pred_elements),
            }
        else:
            details['clause_diffs'][clause_type] = {
                'status': 'same'
            }

    return different_clauses, details


# ============================================================================
# Test Function
# ============================================================================

def test_clause_extractor():
    """Test the clause extractor with various SQL queries."""

    test_cases = [
        # Simple query
        "SELECT name, age FROM users WHERE age > 20",

        # With JOIN
        "SELECT u.name, o.total FROM users u LEFT JOIN orders o ON u.id = o.user_id WHERE u.age > 20",

        # With GROUP BY and HAVING
        "SELECT dept, COUNT(*) as cnt FROM employees GROUP BY dept HAVING COUNT(*) > 5",

        # With ORDER BY and LIMIT
        "SELECT name FROM users ORDER BY created_at DESC LIMIT 10",

        # With CTE
        "WITH active_users AS (SELECT * FROM users WHERE status = 'active') SELECT name FROM active_users",

        # With Subquery
        "SELECT name FROM users WHERE id IN (SELECT user_id FROM orders WHERE total > 100)",

        # Complex query
        """
        SELECT u.name, COUNT(o.id) as order_count
        FROM users u
        LEFT JOIN orders o ON u.id = o.user_id
        WHERE u.status = 'active' AND u.age > 18
        GROUP BY u.name
        HAVING COUNT(o.id) > 0
        ORDER BY order_count DESC
        LIMIT 10
        """,

        # UNION
        "SELECT name FROM users WHERE age > 20 UNION SELECT name FROM admins WHERE level > 5",
    ]

    print("=" * 80)
    print(" Clause Extractor Test ")
    print("=" * 80)

    for i, sql in enumerate(test_cases):
        print(f"\n[Test {i + 1}]")
        print(f"SQL: {sql[:100]}...")

        clauses = extract_clauses(sql)
        positions = get_clause_positions(sql)

        print("\nExtracted Clauses:")
        for clause_type, elements in clauses.items():
            if elements:
                print(f"  {clause_type}: {elements}")

        print("\nClause Positions:")
        for clause_type, (start, end) in positions.items():
            print(f"  {clause_type}: ({start}, {end})")

        print("-" * 40)

    print("\n[Test Complete]")


if __name__ == "__main__":
    test_clause_extractor()
