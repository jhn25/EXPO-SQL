"""
Reasoning Grounder

Maps reasoning sentences to SQL clauses for segment-level credit assignment.

Key Idea:
- Extract entities (tables, columns, values) from SQL
- Find which reasoning sentences mention these entities
- Assign clause-level reward to corresponding reasoning sentences
"""

import re
from typing import Dict, List, Tuple, Optional, Set
import sqlparse
from sqlparse.sql import IdentifierList, Identifier, Where, Parenthesis, Function
from sqlparse.tokens import Keyword, DML, Name, String, Number, Punctuation


# ============================================================================
# SQL Entity Extraction
# ============================================================================

def extract_sql_entities(sql: str) -> Dict[str, Set[str]]:
    """
    Extract entities (tables, columns, values, keywords) from SQL.

    Returns:
        Dict with keys: 'tables', 'columns', 'values', 'functions'
    """
    entities = {
        'tables': set(),
        'columns': set(),
        'values': set(),
        'functions': set(),
        'aliases': {},  # alias -> table mapping
    }

    try:
        parsed = sqlparse.parse(sql)[0]
        _extract_from_tokens(parsed.tokens, entities, context=None)
    except Exception as e:
        # Fallback to regex-based extraction
        _extract_with_regex(sql, entities)

    return entities


def _extract_from_tokens(tokens, entities: Dict, context: Optional[str]):
    """Recursively extract entities from SQL tokens."""
    i = 0
    while i < len(tokens):
        token = tokens[i]

        # Skip whitespace
        if token.is_whitespace:
            i += 1
            continue

        # Track context (FROM, JOIN, WHERE, SELECT, etc.)
        if token.ttype is Keyword or token.ttype is DML:
            keyword = token.value.upper()
            if keyword in ('FROM', 'JOIN', 'INNER', 'LEFT', 'RIGHT', 'OUTER', 'CROSS'):
                context = 'FROM'
            elif keyword in ('WHERE', 'AND', 'OR', 'ON'):
                context = 'WHERE'
            elif keyword == 'SELECT':
                context = 'SELECT'
            elif keyword in ('GROUP', 'ORDER', 'HAVING'):
                context = keyword

        # Handle identifiers
        if isinstance(token, Identifier):
            name = token.get_real_name()
            alias = token.get_alias()

            if context == 'FROM':
                if name:
                    entities['tables'].add(name.lower())
                if alias:
                    entities['aliases'][alias.lower()] = name.lower() if name else alias.lower()
            elif context in ('SELECT', 'WHERE', 'GROUP', 'ORDER', 'HAVING'):
                if name:
                    entities['columns'].add(name.lower())

        # Handle identifier lists
        elif isinstance(token, IdentifierList):
            for identifier in token.get_identifiers():
                if isinstance(identifier, Identifier):
                    name = identifier.get_real_name()
                    alias = identifier.get_alias()

                    if context == 'FROM':
                        if name:
                            entities['tables'].add(name.lower())
                        if alias:
                            entities['aliases'][alias.lower()] = name.lower() if name else alias.lower()
                    else:
                        if name:
                            entities['columns'].add(name.lower())

        # Handle functions
        elif isinstance(token, Function):
            func_name = token.get_real_name()
            if func_name:
                entities['functions'].add(func_name.upper())

        # Handle string/number values
        elif token.ttype in (String.Single, String.Double, String.Symbol):
            value = token.value.strip("'\"")
            if len(value) > 0:
                entities['values'].add(value.lower())
        elif token.ttype in (Number.Integer, Number.Float):
            entities['values'].add(token.value)

        # Handle WHERE clause
        elif isinstance(token, Where):
            _extract_from_tokens(token.tokens, entities, context='WHERE')

        # Handle parentheses (subqueries)
        elif isinstance(token, Parenthesis):
            _extract_from_tokens(token.tokens, entities, context=context)

        # Handle plain names
        elif token.ttype is Name:
            if context == 'FROM':
                entities['tables'].add(token.value.lower())
            elif context in ('SELECT', 'WHERE'):
                entities['columns'].add(token.value.lower())

        i += 1


def _extract_with_regex(sql: str, entities: Dict):
    """Fallback regex-based entity extraction."""
    sql_lower = sql.lower()

    # Extract tables (after FROM, JOIN)
    table_pattern = r'(?:from|join)\s+([a-z_][a-z0-9_]*)'
    for match in re.finditer(table_pattern, sql_lower):
        entities['tables'].add(match.group(1))

    # Extract string values
    string_pattern = r"'([^']+)'"
    for match in re.finditer(string_pattern, sql):
        entities['values'].add(match.group(1).lower())

    # Extract numeric values
    num_pattern = r'\b(\d+(?:\.\d+)?)\b'
    for match in re.finditer(num_pattern, sql):
        entities['values'].add(match.group(1))

    # Extract column-like identifiers
    col_pattern = r'(?:select|where|and|or|on|by)\s+([a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)?)'
    for match in re.finditer(col_pattern, sql_lower):
        entities['columns'].add(match.group(1))


# ============================================================================
# Clause Entity Mapping
# ============================================================================

def get_clause_entities(sql: str) -> Dict[str, Set[str]]:
    """
    Map each SQL clause to its relevant entities.

    Returns:
        Dict mapping clause_type -> set of entities (tables, columns, values)
    """
    clause_entities = {
        'SELECT': set(),
        'FROM': set(),
        'JOIN': set(),
        'WHERE': set(),
        'GROUP_BY': set(),
        'HAVING': set(),
        'ORDER_BY': set(),
        'LIMIT': set(),
    }

    sql_upper = sql.upper()
    sql_lower = sql.lower()

    # Split SQL into rough clauses
    # This is a simplified approach - could use sqlparse for better accuracy

    # Find clause boundaries
    clause_starts = {}
    for clause in ['SELECT', 'FROM', 'WHERE', 'GROUP BY', 'HAVING', 'ORDER BY', 'LIMIT']:
        pattern = r'\b' + clause + r'\b'
        match = re.search(pattern, sql_upper)
        if match:
            clause_key = clause.replace(' ', '_')
            clause_starts[clause_key] = match.start()

    # Handle JOIN separately (can appear multiple times)
    join_pattern = r'\b(?:INNER\s+)?(?:LEFT\s+)?(?:RIGHT\s+)?(?:OUTER\s+)?(?:CROSS\s+)?JOIN\b'
    join_matches = list(re.finditer(join_pattern, sql_upper))
    if join_matches:
        clause_starts['JOIN'] = join_matches[0].start()

    # Sort by position
    sorted_clauses = sorted(clause_starts.items(), key=lambda x: x[1])

    # Extract entities for each clause segment
    for i, (clause_type, start) in enumerate(sorted_clauses):
        if i + 1 < len(sorted_clauses):
            end = sorted_clauses[i + 1][1]
        else:
            end = len(sql)

        clause_text = sql[start:end].lower()

        # Extract tables (for FROM, JOIN)
        if clause_type in ('FROM', 'JOIN'):
            table_pattern = r'(?:from|join)\s+([a-z_][a-z0-9_]*)'
            for match in re.finditer(table_pattern, clause_text):
                clause_entities[clause_type].add(match.group(1))

        # Extract column references
        col_pattern = r'([a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)?)(?=\s*[,=<>!]|\s+(?:as|asc|desc|and|or|in|like|between|is)|\s*\)|\s*$)'
        for match in re.finditer(col_pattern, clause_text):
            col = match.group(1)
            # Filter out SQL keywords
            if col.upper() not in ('SELECT', 'FROM', 'WHERE', 'AND', 'OR', 'AS', 'ON',
                                   'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER', 'GROUP',
                                   'ORDER', 'BY', 'HAVING', 'LIMIT', 'ASC', 'DESC',
                                   'COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'DISTINCT'):
                clause_entities[clause_type].add(col)

        # Extract string values
        string_pattern = r"'([^']+)'"
        for match in re.finditer(string_pattern, clause_text):
            clause_entities[clause_type].add(match.group(1).lower())

        # Extract numeric values
        num_pattern = r'\b(\d+(?:\.\d+)?)\b'
        for match in re.finditer(num_pattern, clause_text):
            clause_entities[clause_type].add(match.group(1))

    return clause_entities


# ============================================================================
# Reasoning Sentence Segmentation
# ============================================================================

def segment_reasoning(reasoning_text: str) -> List[Tuple[str, int, int]]:
    """
    Segment reasoning text into sentences with character positions.

    Returns:
        List of (sentence, start_char, end_char) tuples
    """
    if not reasoning_text or not reasoning_text.strip():
        return []

    sentences = []

    # Split by newlines first, then by sentence endings
    lines = reasoning_text.split('\n')

    current_pos = 0
    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            next_newline = reasoning_text.find('\n', current_pos)
            if next_newline == -1:
                # No more newlines, we're done
                break
            current_pos = next_newline + 1
            continue

        # Remove leading numbers/bullets: "1.", "2)", "-", "•"
        clean_line = re.sub(r'^[\d]+[.)]\s*', '', line_stripped)
        clean_line = re.sub(r'^[-•]\s*', '', clean_line)
        clean_line = clean_line.strip()

        # Skip if too short (just numbers or punctuation)
        if len(clean_line) < 5:
            current_pos = reasoning_text.find(line_stripped, current_pos) + len(line_stripped)
            continue

        # Find actual position in original text
        start = reasoning_text.find(line_stripped, current_pos)
        if start == -1:
            start = current_pos
        end = start + len(line_stripped)

        sentences.append((line_stripped, start, end))
        current_pos = end

    # If no sentences found, treat whole text as one segment
    if not sentences and reasoning_text.strip():
        sentences = [(reasoning_text.strip(), 0, len(reasoning_text))]

    return sentences


# ============================================================================
# Reasoning-to-Clause Grounding
# ============================================================================

# Keywords that suggest specific clause types
CLAUSE_KEYWORDS = {
    'SELECT': {'select', 'column', 'field', 'retrieve', 'get', 'fetch', 'output'},
    'FROM': {'from', 'table', 'data'},
    'JOIN': {'join', 'connect', 'combine', 'merge', 'link'},
    'WHERE': {'where', 'filter', 'condition', 'only', 'restrict'},
    'GROUP_BY': {'group', 'aggregate', 'summarize', 'per', 'each'},
    'HAVING': {'having', 'group condition'},
    'ORDER_BY': {'order', 'sort', 'rank', 'top', 'asc', 'desc'},
    'LIMIT': {'limit', 'top', 'first', 'only'},
}


def ground_reasoning_to_clauses(
    reasoning_text: str,
    pred_sql: str,
    clause_token_positions: Dict[str, Tuple[int, int]],
) -> List[Tuple[int, int, str]]:
    """
    Ground reasoning sentences to SQL clauses.
    Each sentence is mapped to exactly ONE best-matching clause.

    Args:
        reasoning_text: The <think>...</think> content
        pred_sql: Predicted SQL query
        clause_token_positions: SQL clause token positions (from token_mapper)

    Returns:
        List of (start_char, end_char, clause_type) for each grounded sentence
    """
    if not reasoning_text or not pred_sql:
        return []

    # Get entities for each clause
    clause_entities = get_clause_entities(pred_sql)

    # Segment reasoning
    sentences = segment_reasoning(reasoning_text)

    # Ground each sentence to ONE best clause
    grounded_sentences = []

    for sentence, start, end in sentences:
        sentence_lower = sentence.lower()

        # Score each clause based on entity/keyword matches
        clause_scores = {}

        for clause_type in clause_token_positions.keys():
            score = 0

            # Check entity matches (strong signal)
            entities = clause_entities.get(clause_type, set())
            for entity in entities:
                if entity in sentence_lower:
                    score += 2

            # Check keyword matches
            keywords = CLAUSE_KEYWORDS.get(clause_type, set())
            for keyword in keywords:
                if keyword in sentence_lower:
                    score += 1

            if score > 0:
                clause_scores[clause_type] = score

        # Assign sentence to BEST scoring clause only
        if clause_scores:
            best_clause = max(clause_scores, key=clause_scores.get)
            grounded_sentences.append((start, end, best_clause))

    return grounded_sentences


def map_reasoning_to_tokens(
    response: str,
    reasoning_text: str,
    grounded_sentences: List[Tuple[int, int, str]],
    tokenizer,
    response_start_offset: int = 0,
) -> List[Tuple[int, int, str]]:
    """
    Convert reasoning char positions to token positions.

    Args:
        response: Full model response
        reasoning_text: The <think>...</think> content
        grounded_sentences: List of (start_char, end_char, clause_type)
        tokenizer: HuggingFace tokenizer
        response_start_offset: Token offset where response starts

    Returns:
        List of (start_token, end_token, clause_type) for each grounded sentence
    """
    if not grounded_sentences:
        return []

    # Find reasoning start in response
    think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
    if not think_match:
        return []

    reasoning_start_char = think_match.start(1)  # Start of content inside <think>

    # Get char to token mapping
    encoding = tokenizer(response, return_offsets_mapping=True, add_special_tokens=False)
    offsets = encoding['offset_mapping']

    # Create char -> token mapping
    char_to_token = [None] * len(response)
    for token_idx, (start, end) in enumerate(offsets):
        for char_idx in range(start, end):
            if char_idx < len(char_to_token):
                char_to_token[char_idx] = token_idx

    # Convert each sentence's char positions to tokens
    token_sentences = []

    for rel_start, rel_end, clause_type in grounded_sentences:
        # Convert to absolute positions in response
        abs_start = reasoning_start_char + rel_start
        abs_end = reasoning_start_char + rel_end

        # Find token indices
        start_token = None
        for i in range(abs_start, min(abs_end, len(char_to_token))):
            if char_to_token[i] is not None:
                start_token = char_to_token[i]
                break

        end_token = None
        for i in range(min(abs_end - 1, len(char_to_token) - 1), abs_start - 1, -1):
            if char_to_token[i] is not None:
                end_token = char_to_token[i]
                break

        if start_token is not None and end_token is not None:
            token_sentences.append((
                start_token + response_start_offset,
                end_token + response_start_offset + 1,
                clause_type
            ))

    return token_sentences


# ============================================================================
# Main Interface
# ============================================================================

def compute_reasoning_grounding(
    response: str,
    pred_sql: str,
    clause_token_positions: Dict[str, Tuple[int, int]],
    tokenizer,
    response_start_offset: int = 0,
) -> List[Tuple[int, int, str]]:
    """
    Main function: Ground reasoning sentences to SQL clauses.
    Each sentence is mapped to exactly ONE best-matching clause.

    Args:
        response: Full model response (including <think> and <answer> tags)
        pred_sql: Predicted SQL query
        clause_token_positions: SQL clause token positions
        tokenizer: HuggingFace tokenizer
        response_start_offset: Token offset where response starts

    Returns:
        List of (start_token, end_token, clause_type) for each grounded sentence
    """
    # Extract reasoning text
    think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
    if not think_match:
        return []

    reasoning_text = think_match.group(1)

    # Check if reasoning is empty or just whitespace
    if not reasoning_text or not reasoning_text.strip():
        return []

    # Ground reasoning sentences to clauses (char positions)
    grounded_sentences = ground_reasoning_to_clauses(
        reasoning_text, pred_sql, clause_token_positions
    )

    # Convert to token positions
    token_sentences = map_reasoning_to_tokens(
        response, reasoning_text, grounded_sentences,
        tokenizer, response_start_offset
    )

    return token_sentences


# ============================================================================
# Test Function
# ============================================================================

def test_reasoning_grounder():
    """Test the reasoning grounder."""

    print("=" * 80)
    print(" Reasoning Grounder Test ")
    print("=" * 80)

    # Test SQL entity extraction
    print("\n[Test 1: SQL Entity Extraction]")
    sql = "SELECT p.name, SUM(s.quantity) FROM products p JOIN sales s ON p.id = s.product_id WHERE s.city = 'NYC' AND s.year = 2024 GROUP BY p.name ORDER BY SUM(s.quantity) DESC LIMIT 10"

    entities = extract_sql_entities(sql)
    print(f"SQL: {sql}")
    print(f"Tables: {entities['tables']}")
    print(f"Columns: {entities['columns']}")
    print(f"Values: {entities['values']}")

    # Test clause entity mapping
    print("\n[Test 2: Clause Entity Mapping]")
    clause_entities = get_clause_entities(sql)
    for clause, ents in clause_entities.items():
        if ents:
            print(f"  {clause}: {ents}")

    # Test reasoning segmentation
    print("\n[Test 3: Reasoning Segmentation]")
    reasoning = """To answer this question, I need to:
1. Join products and sales tables using product_id
2. Filter for NYC city and year 2024
3. Group by product name to aggregate sales
4. Order by total quantity descending
5. Limit to top 10 results"""

    sentences = segment_reasoning(reasoning)
    for sent, start, end in sentences:
        print(f"  [{start}:{end}] {sent[:50]}...")

    # Test grounding
    print("\n[Test 4: Reasoning Grounding]")
    # Mock clause positions
    clause_positions = {
        'SELECT': (0, 10),
        'FROM': (10, 20),
        'JOIN': (20, 30),
        'WHERE': (30, 40),
        'GROUP_BY': (40, 50),
        'ORDER_BY': (50, 60),
        'LIMIT': (60, 70),
    }

    # V4-2: Returns List[Tuple[int, int, str]] - each sentence -> ONE clause
    grounding = ground_reasoning_to_clauses(reasoning, sql, clause_positions)
    print("Grounded sentences (start_char, end_char, clause):")
    for start, end, clause in grounding:
        sent_text = reasoning[start:end]
        print(f"  {clause}: [{start}:{end}] {sent_text[:50]}..." if len(sent_text) > 50 else f"  {clause}: [{start}:{end}] {sent_text}")

    print("\n" + "=" * 80)
    print("[Test Complete]")


if __name__ == "__main__":
    test_reasoning_grounder()
