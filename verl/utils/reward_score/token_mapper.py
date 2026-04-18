"""
Token Mapper

Maps SQL clause positions to token indices for token-level reward assignment.
"""

import re
from typing import Dict, List, Tuple, Optional, Any

try:
    from .clause_extractor import get_clause_positions, CLAUSE_TYPES
except ImportError:
    from clause_extractor import get_clause_positions, CLAUSE_TYPES


def get_char_to_token_mapping(text: str, tokenizer) -> List[Optional[int]]:
    """
    Create mapping from character position to token index.

    Args:
        text: Input text
        tokenizer: HuggingFace tokenizer

    Returns:
        List where index i contains the token index for character i
    """
    # Tokenize with offset mapping
    encoding = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = encoding['offset_mapping']

    # Create char -> token mapping
    char_to_token = [None] * len(text)

    for token_idx, (start, end) in enumerate(offsets):
        for char_idx in range(start, end):
            if char_idx < len(char_to_token):
                char_to_token[char_idx] = token_idx

    return char_to_token


def map_clause_to_tokens(
    sql: str,
    tokenizer,
    sql_start_offset: int = 0
) -> Dict[str, Tuple[int, int]]:
    """
    Map each SQL clause to token index range.

    Args:
        sql: SQL query string
        tokenizer: HuggingFace tokenizer
        sql_start_offset: Token offset where SQL starts in the full sequence

    Returns:
        Dictionary mapping clause type to (start_token_idx, end_token_idx)
    """
    # Get character positions of each clause
    char_positions = get_clause_positions(sql)

    # Get char to token mapping
    char_to_token = get_char_to_token_mapping(sql, tokenizer)

    token_positions = {}

    for clause_type, (char_start, char_end) in char_positions.items():
        # Find first non-None token for start
        start_token = None
        for i in range(char_start, min(char_end, len(char_to_token))):
            if char_to_token[i] is not None:
                start_token = char_to_token[i]
                break

        # Find last non-None token for end
        end_token = None
        for i in range(min(char_end - 1, len(char_to_token) - 1), char_start - 1, -1):
            if char_to_token[i] is not None:
                end_token = char_to_token[i]
                break

        if start_token is not None and end_token is not None:
            # Add offset and make end exclusive
            token_positions[clause_type] = (
                start_token + sql_start_offset,
                end_token + sql_start_offset + 1
            )

    return token_positions


def find_sql_in_response(response: str, sql: str) -> Optional[int]:
    """
    Find the starting character position of SQL in the response.

    Args:
        response: Full model response
        sql: SQL query to find

    Returns:
        Character offset where SQL starts, or None if not found
    """
    # Try to find SQL directly
    idx = response.find(sql)
    if idx >= 0:
        return idx

    # Try normalized version
    normalized_sql = re.sub(r'\s+', ' ', sql).strip()
    normalized_response = re.sub(r'\s+', ' ', response)

    idx = normalized_response.find(normalized_sql)
    if idx >= 0:
        # Map back to original position (approximate)
        return idx

    return None


def map_response_clauses_to_tokens(
    response: str,
    sql: str,
    tokenizer,
    response_start_offset: int = 0
) -> Dict[str, Tuple[int, int]]:
    """
    Map SQL clauses in a full response to token indices.

    Args:
        response: Full model response text
        sql: SQL query extracted from response
        tokenizer: HuggingFace tokenizer
        response_start_offset: Token offset where response starts

    Returns:
        Dictionary mapping clause type to (start_token_idx, end_token_idx)
    """
    # Find where SQL starts in response
    sql_char_start = find_sql_in_response(response, sql)

    if sql_char_start is None:
        # SQL not found, return empty
        return {}

    # Get char to token mapping for full response
    char_to_token = get_char_to_token_mapping(response, tokenizer)

    # Find token offset for SQL start
    sql_token_start = None
    for i in range(sql_char_start, len(char_to_token)):
        if char_to_token[i] is not None:
            sql_token_start = char_to_token[i]
            break

    if sql_token_start is None:
        return {}

    # Get clause positions within SQL
    clause_char_positions = get_clause_positions(sql)

    token_positions = {}

    for clause_type, (rel_char_start, rel_char_end) in clause_char_positions.items():
        # Convert to absolute positions in response
        abs_char_start = sql_char_start + rel_char_start
        abs_char_end = sql_char_start + rel_char_end

        # Find token indices
        start_token = None
        for i in range(abs_char_start, min(abs_char_end, len(char_to_token))):
            if char_to_token[i] is not None:
                start_token = char_to_token[i]
                break

        end_token = None
        for i in range(min(abs_char_end - 1, len(char_to_token) - 1), abs_char_start - 1, -1):
            if char_to_token[i] is not None:
                end_token = char_to_token[i]
                break

        if start_token is not None and end_token is not None:
            token_positions[clause_type] = (
                start_token + response_start_offset,
                end_token + response_start_offset + 1
            )

    return token_positions


# ============================================================================
# Test Function
# ============================================================================

def test_token_mapper():
    """Test the token mapper."""

    # Try to import transformers for testing
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        has_tokenizer = True
    except ImportError:
        print("[Warning] transformers not installed, using mock tokenizer")
        has_tokenizer = False

        # Mock tokenizer for testing
        class MockTokenizer:
            def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
                # Simple word-based tokenization
                tokens = text.split()
                offsets = []
                pos = 0
                for token in tokens:
                    start = text.find(token, pos)
                    end = start + len(token)
                    offsets.append((start, end))
                    pos = end
                return {
                    'input_ids': list(range(len(tokens))),
                    'offset_mapping': offsets
                }

        tokenizer = MockTokenizer()

    test_cases = [
        "SELECT name, age FROM users WHERE age > 20",
        "SELECT u.name FROM users u LEFT JOIN orders o ON u.id = o.user_id WHERE u.age > 20",
        "SELECT dept, COUNT(*) FROM employees GROUP BY dept HAVING COUNT(*) > 5 ORDER BY dept LIMIT 10",
    ]

    print("=" * 80)
    print(" Token Mapper Test ")
    print("=" * 80)

    for i, sql in enumerate(test_cases):
        print(f"\n[Test {i + 1}]")
        print(f"SQL: {sql}")

        # Test direct SQL mapping
        token_positions = map_clause_to_tokens(sql, tokenizer)

        print("\nClause Token Positions:")
        for clause_type, (start, end) in token_positions.items():
            # Get the actual tokens for verification
            encoding = tokenizer(sql, add_special_tokens=False)
            tokens = encoding['input_ids'][start:end] if has_tokenizer else list(range(start, end))
            print(f"  {clause_type}: tokens[{start}:{end}] (count={end - start})")

        # Test with full response
        response = f"<think>Let me write a query.</think><answer>```sql\n{sql}\n```</answer>"
        response_positions = map_response_clauses_to_tokens(response, sql, tokenizer)

        print("\nIn Full Response:")
        for clause_type, (start, end) in response_positions.items():
            print(f"  {clause_type}: tokens[{start}:{end}]")

        print("-" * 40)

    print("\n[Test Complete]")


if __name__ == "__main__":
    test_token_mapper()
