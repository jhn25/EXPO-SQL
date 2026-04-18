"""
Reward Builder (V4)

Builds token-level reward tensors based on execution results.
- Execution Error: penalty on error-causing clause
- Mismatch: penalty on causal clauses (via clause replacement test)
"""

import torch
from typing import Dict, List, Tuple, Optional, Any, Set

try:
    from .clause_credit import compute_clause_credits, credit_to_reward, CLAUSE_TYPES
    from .token_mapper import map_response_clauses_to_tokens
    from .error_parser import analyze_execution_error, analyze_execution_error_v4
    from .causal_analyzer import find_causal_clauses, get_causal_clause_positions, find_causal_clauses_v4
except ImportError:
    from clause_credit import compute_clause_credits, credit_to_reward, CLAUSE_TYPES
    from token_mapper import map_response_clauses_to_tokens
    from error_parser import analyze_execution_error, analyze_execution_error_v4
    from causal_analyzer import find_causal_clauses, get_causal_clause_positions, find_causal_clauses_v4


# SQL Execution Order for cascading penalty
SQL_EXEC_ORDER = ['FROM', 'JOIN', 'WHERE', 'GROUP_BY', 'HAVING', 'SELECT', 'ORDER_BY', 'LIMIT']


def build_token_rewards(
    clause_credits: Dict[str, float],
    clause_token_positions: Dict[str, Tuple[int, int]],
    seq_len: int,
    default_reward: float = 0.0,
    min_reward: float = -3.0,
    max_reward: float = 1.0,
) -> torch.Tensor:
    """
    Build token-level reward tensor from clause credits.

    Args:
        clause_credits: Dictionary mapping clause type to F1 score [0, 1]
        clause_token_positions: Dictionary mapping clause type to (start, end) token indices
        seq_len: Total sequence length
        default_reward: Default reward for tokens not in any clause
        min_reward: Minimum reward (for credit=0)
        max_reward: Maximum reward (for credit=1)

    Returns:
        Tensor of shape (seq_len,) with per-token rewards
    """
    rewards = torch.full((seq_len,), default_reward, dtype=torch.float32)

    for clause_type, (start, end) in clause_token_positions.items():
        if clause_type in clause_credits:
            # Convert credit [0, 1] to reward [min_reward, max_reward]
            credit = clause_credits[clause_type]
            reward = credit_to_reward(credit, min_reward, max_reward)

            # Assign reward to all tokens in this clause
            start = max(0, start)
            end = min(seq_len, end)
            rewards[start:end] = reward

    return rewards


def build_hierarchical_token_rewards(
    format_correct: bool,
    exec_status: str,
    clause_credits: Optional[Dict[str, float]],
    clause_token_positions: Optional[Dict[str, Tuple[int, int]]],
    seq_len: int,
    response_start: int = 0,
    response_end: Optional[int] = None,
    format_reward: float = 1.0,
    exec_reward: float = 2.0,
    result_reward: float = 3.0,
) -> torch.Tensor:
    """
    Build token-level rewards with hierarchical structure.

    Hierarchical rewards:
    1. Format Reward: Applied to all response tokens
    2. Exec Reward: Applied to all response tokens (if format correct)
    3. Result Reward:
       - Match: Applied to all response tokens
       - Mismatch: Applied per-clause based on credits

    Args:
        format_correct: Whether format is correct
        exec_status: One of 'Match', 'Mismatch', 'Unexecutable', 'Gold Error'
        clause_credits: Per-clause F1 credits (for Mismatch case)
        clause_token_positions: Per-clause token positions (for Mismatch case)
        seq_len: Total sequence length
        response_start: Start token index of response
        response_end: End token index of response (default: seq_len)
        format_reward: Reward for correct format
        exec_reward: Reward for executable SQL
        result_reward: Reward for matching result

    Returns:
        Tensor of shape (seq_len,) with per-token rewards
    """
    if response_end is None:
        response_end = seq_len

    rewards = torch.zeros(seq_len, dtype=torch.float32)

    # 1. Format Reward - all response tokens
    if format_correct:
        rewards[response_start:response_end] += format_reward
    else:
        rewards[response_start:response_end] -= format_reward
        return rewards  # If format wrong, no further rewards

    # 2. Exec Reward - all response tokens
    if exec_status == 'Unexecutable':
        rewards[response_start:response_end] -= exec_reward
        return rewards
    elif exec_status == 'Gold Error':
        # No exec reward, but continue
        pass
    else:
        # Executable (Match or Mismatch)
        rewards[response_start:response_end] += exec_reward

    # 3. Result Reward
    if exec_status == 'Match':
        # Full result reward for all response tokens
        rewards[response_start:response_end] += result_reward

    elif exec_status == 'Mismatch' and clause_credits is not None and clause_token_positions is not None:
        # Per-clause result reward based on credits
        for clause_type, (start, end) in clause_token_positions.items():
            if clause_type in clause_credits:
                credit = clause_credits[clause_type]
                # Map credit [0, 1] to result_reward range [-result_reward, +result_reward]
                clause_result_reward = credit_to_reward(credit, -result_reward, result_reward)

                start = max(response_start, start)
                end = min(response_end, end)
                rewards[start:end] += clause_result_reward

    return rewards


def compute_clause_level_rewards(
    pred_sql: str,
    gold_sql: str,
    response_text: str,
    tokenizer,
    seq_len: int,
    response_start: int = 0,
) -> Tuple[torch.Tensor, Dict]:
    """
    Compute clause-level token rewards by comparing pred and gold SQL.

    Args:
        pred_sql: Predicted SQL query
        gold_sql: Gold SQL query
        response_text: Full response text
        tokenizer: HuggingFace tokenizer
        seq_len: Total sequence length
        response_start: Token offset where response starts

    Returns:
        rewards: Tensor of shape (seq_len,) with per-token rewards
        details: Dictionary with credit details
    """
    # Compute clause credits
    clause_credits, credit_details = compute_clause_credits(pred_sql, gold_sql)

    # Map clauses to token positions
    clause_token_positions = map_response_clauses_to_tokens(
        response_text, pred_sql, tokenizer, response_start
    )

    # Build token rewards
    rewards = build_token_rewards(
        clause_credits,
        clause_token_positions,
        seq_len
    )

    details = {
        'clause_credits': clause_credits,
        'credit_details': credit_details,
        'clause_token_positions': clause_token_positions,
    }

    return rewards, details


# ============================================================================
# V4: Execution-based Credit Assignment (New Scoring System)
# ============================================================================

"""
New Hierarchical Scoring System (V4):

| Case         | Error/Causal Clause | Normal Clause |
|--------------|------------------|-------------|
| Match        | +2.0             | +2.0        |
| Mismatch     | 0                | +1.0        |
| Exec Error   | -0.5             | 0           |
| Format Error | -1.0             | -1.0        |

Score Range: -1.0 ~ +2.0
Hierarchy: Format Error < Exec Error < Mismatch < Match (no overlap)

Note: No cascading - only clauses containing the actual error token are penalized.
"""

# =============================================================================
# V4-0: Clause-level credit assignment with ±1.5 scale
# - Different rewards per SQL clause (error/causal distinction)
# - Reasoning handled identically to SQL (no distinction)
# =============================================================================
V40_SCORE_MATCH = 1.5
V40_SCORE_MISMATCH_NORMAL = 0.5
V40_SCORE_MISMATCH_CAUSE = -0.5
V40_SCORE_EXEC_ERROR_NORMAL = -0.5
V40_SCORE_EXEC_ERROR_CAUSE = -1.5
V40_SCORE_FORMAT_ERROR = -1.5

# =============================================================================
# V4-1: Stronger signal + Reasoning/SQL differentiation
# - Match is rare (32%), so use strong positive (+3)
# - Mismatch: executable, so reasoning +, only SQL causal clauses -
# - Exec Error: overall negative, causal clauses penalized more strongly
# =============================================================================

# Match: reward strongly
SCORE_MATCH_REASONING = 3.0
SCORE_MATCH_SQL = 3.0

# Mismatch: reasoning positive, SQL differentiated
SCORE_MISMATCH_REASONING = 0.5
SCORE_MISMATCH_SQL_NORMAL = 0.5
SCORE_MISMATCH_SQL_CAUSE = -1.5

# Exec Error: execution failed, overall negative
SCORE_EXEC_ERROR_REASONING = -1.0
SCORE_EXEC_ERROR_SQL_NORMAL = -1.0
SCORE_EXEC_ERROR_SQL_CAUSE = -2.5

# Format Error: complete failure
SCORE_FORMAT_ERROR = -3.0

# Backward compatibility aliases
SCORE_MATCH = SCORE_MATCH_SQL
SCORE_MISMATCH_NORMAL = SCORE_MISMATCH_SQL_NORMAL
SCORE_MISMATCH_CAUSE = SCORE_MISMATCH_SQL_CAUSE
SCORE_EXEC_ERROR_NORMAL = SCORE_EXEC_ERROR_SQL_NORMAL
SCORE_EXEC_ERROR_CAUSE = SCORE_EXEC_ERROR_SQL_CAUSE

# =============================================================================
# V4-2: Reasoning Grounding + Moderate reward range
# - Restore reward range (+/-1.5)
# - Apply identical reward by grounding reasoning to SQL clauses
# - Treat empty reasoning as format error
# =============================================================================

V42_SCORE_MATCH = 1.5
V42_SCORE_MISMATCH_NORMAL = 0.5
V42_SCORE_MISMATCH_CAUSE = -0.5
V42_SCORE_EXEC_ERROR_NORMAL = -0.5
V42_SCORE_EXEC_ERROR_CAUSE = -1.0
V42_SCORE_FORMAT_ERROR = -1.5
V42_SCORE_EMPTY_REASONING = -1.5  # Empty reasoning penalty

# =============================================================================
# V4-4: Reasoning Grounding + Lower mismatch normal reward
# - Based on V4-2 but lowers mismatch normal reward (0.5 -> 0.1)
# - Mitigates the issue of high rewards despite incorrect results
# =============================================================================

V44_SCORE_MATCH = 1.5
V44_SCORE_MISMATCH_NORMAL = 0.1  # Lowered from 0.5 in V4-2
V44_SCORE_MISMATCH_CAUSE = -0.5
V44_SCORE_EXEC_ERROR_NORMAL = -0.5
V44_SCORE_EXEC_ERROR_CAUSE = -1.0
V44_SCORE_FORMAT_ERROR = -1.5
V44_SCORE_EMPTY_REASONING = -1.5

# =============================================================================
# V4-0 Uniform: Ablation - No clause-level credit assignment
# - Same reward range as V4-0
# - But uniform reward across all clauses (no error/causal differentiation)
# - Apply V4-0 "normal" value to all clauses (no additional penalty)
# =============================================================================

V40U_SCORE_MATCH = 1.5
V40U_SCORE_MISMATCH_UNIFORM = 0.5   # Same as V4-0 normal (no cause penalty)
V40U_SCORE_EXEC_ERROR_UNIFORM = -0.5  # Same as V4-0 normal (no cause penalty)
V40U_SCORE_FORMAT_ERROR = -1.5


def build_v4_hierarchical_rewards(
    format_correct: bool,
    exec_status: str,
    error_clauses: Optional[List[str]],
    causal_clauses: Optional[List[str]],
    clause_token_positions: Optional[Dict[str, Tuple[int, int]]],
    seq_len: int,
    response_start: int = 0,
    response_end: Optional[int] = None,
    divergence_clause: Optional[str] = None,
    primary_error_clause: Optional[str] = None,
    sql_start: Optional[int] = None,  # V4-1: SQL start position (for reasoning/SQL separation)
) -> torch.Tensor:
    """
    V4-1: Build token-level rewards with hierarchical scoring.

    Now differentiates between Reasoning and SQL regions:

    Score System (V4-1):
    | Status       | Reasoning | SQL Normal | SQL Cause |
    |--------------|-----------|------------|-----------|
    | Match        | +3.0      | +3.0       | -         |
    | Mismatch     | +0.5      | +0.5       | -1.5      |
    | Exec Error   | -1.0      | -1.0       | -2.5      |
    | Format Error | -3.0      | -3.0       | -3.0      |

    Args:
        format_correct: Whether format is correct
        exec_status: 'Match', 'Mismatch', 'Unexecutable', 'Gold Error'
        error_clauses: List of clauses containing the error token
        causal_clauses: List of clause types that cause result mismatch
        clause_token_positions: Per-clause token positions
        seq_len: Total sequence length
        response_start: Start token index of response
        response_end: End token index of response
        divergence_clause: The first clause where divergence occurred (for Mismatch)
        primary_error_clause: The primary clause that caused the error (for Exec Error)
        sql_start: Start token index of SQL (for reasoning/SQL differentiation)

    Returns:
        Tensor of shape (seq_len,) with per-token rewards
    """
    if response_end is None:
        response_end = seq_len

    # V4-1: default sql_start to response_start for backward compatibility
    if sql_start is None:
        sql_start = response_start

    rewards = torch.zeros(seq_len, dtype=torch.float32)

    # Build token-to-clause assignment (each token belongs to at most one clause)
    token_clause_assignment = {}
    if clause_token_positions:
        sorted_clauses = sorted(clause_token_positions.items(), key=lambda x: x[1][0])
        for clause_type, (start, end) in sorted_clauses:
            start = max(response_start, start)
            end = min(response_end, end)
            for token_idx in range(start, end):
                token_clause_assignment[token_idx] = clause_type

    # Get all clause types present
    all_clauses = set(clause_token_positions.keys()) if clause_token_positions else set()

    # =========================================================================
    # Case 1: Format Error - all tokens get FORMAT_ERROR score
    # =========================================================================
    if not format_correct:
        rewards[response_start:response_end] = SCORE_FORMAT_ERROR
        return rewards

    # =========================================================================
    # Case 2: Exec Error - differentiate reasoning and SQL
    # - Reasoning: EXEC_ERROR_REASONING (-1.0)
    # - SQL normal: EXEC_ERROR_SQL_NORMAL (-1.0)
    # - SQL cause: EXEC_ERROR_SQL_CAUSE (-2.5)
    # =========================================================================
    if exec_status == 'Unexecutable':
        # Reasoning part
        rewards[response_start:sql_start] = SCORE_EXEC_ERROR_REASONING
        # SQL part - default to normal
        rewards[sql_start:response_end] = SCORE_EXEC_ERROR_SQL_NORMAL

        if error_clauses and clause_token_positions:
            error_set = set(error_clauses)
            # Override error clauses with cause penalty
            for token_idx, clause_type in token_clause_assignment.items():
                if clause_type in error_set:
                    rewards[token_idx] = SCORE_EXEC_ERROR_SQL_CAUSE
        else:
            # Can't identify error clauses - all SQL gets cause penalty
            rewards[sql_start:response_end] = SCORE_EXEC_ERROR_SQL_CAUSE
        return rewards

    # =========================================================================
    # Case 3: Gold Error - treat as neutral (0)
    # =========================================================================
    if exec_status == 'Gold Error':
        rewards[response_start:response_end] = 0.0
        return rewards

    # =========================================================================
    # Case 4: Match - strong positive reward
    # - Reasoning: MATCH_REASONING (+3.0)
    # - SQL: MATCH_SQL (+3.0)
    # =========================================================================
    if exec_status == 'Match':
        rewards[response_start:sql_start] = SCORE_MATCH_REASONING
        rewards[sql_start:response_end] = SCORE_MATCH_SQL
        return rewards

    # =========================================================================
    # Case 5: Mismatch - differentiate reasoning and SQL
    # - Reasoning: MISMATCH_REASONING (+0.5) - weak positive (executable)itive
    # - SQL normal: MISMATCH_SQL_NORMAL (+0.5)
    # - SQL cause: MISMATCH_SQL_CAUSE (-1.5)
    # =========================================================================
    if exec_status == 'Mismatch':
        # Reasoning part - weak positive (executable)
        rewards[response_start:sql_start] = SCORE_MISMATCH_REASONING
        # SQL part - default to normal
        rewards[sql_start:response_end] = SCORE_MISMATCH_SQL_NORMAL

        # Only apply clause-level penalty if we have identified causal clauses
        # Empty list means "different structure - use uniform scoring"
        # None means "couldn't process - also use uniform scoring"
        if causal_clauses is not None and len(causal_clauses) > 0 and clause_token_positions:
            causal_set = set(causal_clauses)
            # Override only the causal clauses with cause score
            for token_idx, clause_type in token_clause_assignment.items():
                if clause_type in causal_set:
                    rewards[token_idx] = SCORE_MISMATCH_SQL_CAUSE
        # If causal_clauses is empty or None, keep uniform SCORE_MISMATCH_SQL_NORMAL
        return rewards

    # Default fallback
    rewards[response_start:response_end] = 0.0
    return rewards


def build_v40_token_rewards(
    format_correct: bool,
    exec_status: str,
    error_clauses: Optional[List[str]],
    causal_clauses: Optional[List[str]],
    clause_token_positions: Optional[Dict[str, Tuple[int, int]]],
    seq_len: int,
    response_start: int = 0,
    response_end: Optional[int] = None,
) -> torch.Tensor:
    """
    V4-0: Build token-level rewards with clause-level credit assignment.

    NO reasoning/SQL differentiation - all response tokens treated uniformly.
    Only clause-level error/causal credit is applied.

    Score System (V4-0):
    | Status       | Error Clause | Normal Clause |
    |--------------|--------------|---------------|
    | Match        | +1.5         | +1.5          |
    | Mismatch     | -0.5         | +0.5          |
    | Exec Error   | -1.5         | -0.5          |
    | Format Error | -1.5         | -1.5          |
    """
    if response_end is None:
        response_end = seq_len

    rewards = torch.zeros(seq_len, dtype=torch.float32)

    # Build token-to-clause assignment
    token_clause_assignment = {}
    if clause_token_positions:
        sorted_clauses = sorted(clause_token_positions.items(), key=lambda x: x[1][0])
        for clause_type, (start, end) in sorted_clauses:
            start = max(response_start, start)
            end = min(response_end, end)
            for token_idx in range(start, end):
                token_clause_assignment[token_idx] = clause_type

    # Case 1: Format Error
    if not format_correct:
        rewards[response_start:response_end] = V40_SCORE_FORMAT_ERROR
        return rewards

    # Case 2: Exec Error - clause-level credit
    if exec_status == 'Unexecutable':
        # Default: all get normal score
        rewards[response_start:response_end] = V40_SCORE_EXEC_ERROR_NORMAL

        if error_clauses and clause_token_positions:
            error_set = set(error_clauses)
            # Override error clauses with cause penalty
            for token_idx, clause_type in token_clause_assignment.items():
                if clause_type in error_set:
                    rewards[token_idx] = V40_SCORE_EXEC_ERROR_CAUSE
        else:
            # Can't identify error clauses - all get cause penalty
            rewards[response_start:response_end] = V40_SCORE_EXEC_ERROR_CAUSE
        return rewards

    # Case 3: Gold Error - neutral
    if exec_status == 'Gold Error':
        rewards[response_start:response_end] = 0.0
        return rewards

    # Case 4: Match - all get positive reward
    if exec_status == 'Match':
        rewards[response_start:response_end] = V40_SCORE_MATCH
        return rewards

    # Case 5: Mismatch - clause-level credit
    if exec_status == 'Mismatch':
        # Default: all get normal score
        rewards[response_start:response_end] = V40_SCORE_MISMATCH_NORMAL

        if causal_clauses and clause_token_positions:
            causal_set = set(causal_clauses)
            # Override causal clauses with cause penalty
            for token_idx, clause_type in token_clause_assignment.items():
                if clause_type in causal_set:
                    rewards[token_idx] = V40_SCORE_MISMATCH_CAUSE
        return rewards

    # Default fallback
    rewards[response_start:response_end] = 0.0
    return rewards


def compute_v4_error_penalty_clauses(
    error_msg: str,
    pred_sql: str,
) -> List[str]:
    """
    V4: Compute all clauses that should be penalized for an execution error.

    Uses analyze_execution_error_v4 which:
    1. Finds all clauses using the error token
    2. Applies cascading penalty based on SQL execution order

    Args:
        error_msg: SQL execution error message
        pred_sql: The predicted SQL that caused the error

    Returns:
        List of clause types to penalize
    """
    error_analysis = analyze_execution_error_v4(error_msg, pred_sql)
    return error_analysis.get('penalty_clauses', [])


def compute_v4_mismatch_causal_clauses(
    pred_sql: str,
    gold_sql: str,
    db_path: str,
    timeout: int = 5,
) -> List[str]:
    """
    V4: Compute causal clauses for mismatch using partial execution.

    Uses find_causal_clauses_v4 which:
    1. Executes SQL step-by-step to find divergence point
    2. Returns divergence clause + all downstream clauses
    3. Combines with clause replacement verification

    Args:
        pred_sql: Predicted SQL query
        gold_sql: Gold SQL query
        db_path: Path to database
        timeout: SQL execution timeout

    Returns:
        List of causal clause types
    """
    causal_result = find_causal_clauses_v4(pred_sql, gold_sql, db_path, timeout)
    return causal_result.get('causal_clauses', [])


# ============================================================================
# Test Function
# ============================================================================

def test_reward_builder():
    """Test the reward builder."""

    print("=" * 80)
    print(" Reward Builder Test ")
    print("=" * 80)

    # Test 1: Simple token rewards
    print("\n[Test 1: Simple Token Rewards]")
    clause_credits = {
        'SELECT': 1.0,
        'FROM': 1.0,
        'WHERE': 0.5,
    }
    clause_positions = {
        'SELECT': (0, 5),
        'FROM': (5, 10),
        'WHERE': (10, 15),
    }
    rewards = build_token_rewards(clause_credits, clause_positions, seq_len=20)
    print(f"Clause credits: {clause_credits}")
    print(f"Rewards shape: {rewards.shape}")
    print(f"Rewards: {rewards.tolist()}")

    # Test 2: Hierarchical rewards - Match
    print("\n[Test 2: Hierarchical Rewards - Match]")
    rewards = build_hierarchical_token_rewards(
        format_correct=True,
        exec_status='Match',
        clause_credits=None,
        clause_token_positions=None,
        seq_len=20,
        response_start=5,
        response_end=18,
    )
    print(f"Match case rewards: {rewards.tolist()}")
    print(f"Sum of rewards: {rewards.sum().item():.2f}")

    # Test 3: Hierarchical rewards - Mismatch
    print("\n[Test 3: Hierarchical Rewards - Mismatch]")
    rewards = build_hierarchical_token_rewards(
        format_correct=True,
        exec_status='Mismatch',
        clause_credits=clause_credits,
        clause_token_positions=clause_positions,
        seq_len=20,
        response_start=0,
        response_end=20,
    )
    print(f"Mismatch case rewards: {rewards.tolist()}")
    print(f"Sum of rewards: {rewards.sum().item():.2f}")

    # Test 4: Hierarchical rewards - Format wrong
    print("\n[Test 4: Hierarchical Rewards - Format Wrong]")
    rewards = build_hierarchical_token_rewards(
        format_correct=False,
        exec_status='Mismatch',
        clause_credits=clause_credits,
        clause_token_positions=clause_positions,
        seq_len=20,
        response_start=0,
        response_end=20,
    )
    print(f"Format wrong rewards: {rewards.tolist()}")
    print(f"Sum of rewards: {rewards.sum().item():.2f}")

    # Test 5: Hierarchical rewards - Unexecutable
    print("\n[Test 5: Hierarchical Rewards - Unexecutable]")
    rewards = build_hierarchical_token_rewards(
        format_correct=True,
        exec_status='Unexecutable',
        clause_credits=None,
        clause_token_positions=None,
        seq_len=20,
        response_start=0,
        response_end=20,
    )
    print(f"Unexecutable rewards: {rewards.tolist()}")
    print(f"Sum of rewards: {rewards.sum().item():.2f}")

    print("\n" + "-" * 40)
    print("[Test Complete]")


def test_v4_reward_builder():
    """Test V4 reward builder with new hierarchical scoring system.

    New Scoring (no cascading):
    - Match: All clauses +2.0
    - Mismatch: causal clause=0, normal=+1.0
    - Exec Error: error clause=-0.5, normal=0
    - Format Error: All -1.0
    """

    print("=" * 80)
    print(" V4 Reward Builder Test (No Cascading) ")
    print("=" * 80)

    # Clause positions simulating: SELECT name, age FROM users WHERE age > 30
    clause_positions = {
        'SELECT': (0, 5),    # tokens 0-4
        'FROM': (5, 10),     # tokens 5-9
        'WHERE': (10, 15),   # tokens 10-14
    }

    # Test 1: V4 Match case - all tokens get +1.5
    print("\n[Test 1: V4 Match - All clauses get +1.5]")
    rewards = build_v4_hierarchical_rewards(
        format_correct=True,
        exec_status='Match',
        error_clauses=None,
        causal_clauses=None,
        clause_token_positions=clause_positions,
        seq_len=20,
        response_start=0,
        response_end=15,
    )
    print(f"Rewards per token: {rewards.tolist()}")
    print(f"  SELECT tokens[0:5]: {rewards[0:5].tolist()} (expected: {SCORE_MATCH})")
    print(f"  FROM tokens[5:10]: {rewards[5:10].tolist()} (expected: {SCORE_MATCH})")
    print(f"  WHERE tokens[10:15]: {rewards[10:15].tolist()} (expected: {SCORE_MATCH})")
    assert rewards[0:5].mean().item() == SCORE_MATCH, "Match: SELECT should be +1.5"
    assert rewards[5:10].mean().item() == SCORE_MATCH, "Match: FROM should be +1.5"
    assert rewards[10:15].mean().item() == SCORE_MATCH, "Match: WHERE should be +1.5"

    # Test 2: V4 Format Error - all tokens get -1.5
    print("\n[Test 2: V4 Format Error - All clauses get -1.5]")
    rewards = build_v4_hierarchical_rewards(
        format_correct=False,
        exec_status='Match',  # Doesn't matter
        error_clauses=None,
        causal_clauses=None,
        clause_token_positions=clause_positions,
        seq_len=20,
        response_start=0,
        response_end=15,
    )
    print(f"Rewards per token: {rewards.tolist()}")
    print(f"  All tokens: {rewards[0:15].mean():.2f} (expected: {SCORE_FORMAT_ERROR})")
    assert rewards[0:15].mean().item() == SCORE_FORMAT_ERROR, "Format Error: All should be -1.5"

    # Test 3: V4 Exec Error - only FROM has error token
    print("\n[Test 3: V4 Exec Error - FROM has error token, others normal]")
    error_clauses = ['FROM']  # Only FROM has the error token
    rewards = build_v4_hierarchical_rewards(
        format_correct=True,
        exec_status='Unexecutable',
        error_clauses=error_clauses,
        causal_clauses=None,
        clause_token_positions=clause_positions,
        seq_len=20,
        response_start=0,
        response_end=15,
    )
    print(f"Error clauses: {error_clauses}")
    print(f"Rewards per token: {rewards.tolist()}")
    print(f"  SELECT tokens[0:5] (normal): {rewards[0:5].tolist()} (expected: {SCORE_EXEC_ERROR_NORMAL})")
    print(f"  FROM tokens[5:10] (error): {rewards[5:10].tolist()} (expected: {SCORE_EXEC_ERROR_CAUSE})")
    print(f"  WHERE tokens[10:15] (normal): {rewards[10:15].tolist()} (expected: {SCORE_EXEC_ERROR_NORMAL})")
    assert rewards[5:10].mean().item() == SCORE_EXEC_ERROR_CAUSE, "Exec Error: FROM should be -1.0"
    assert rewards[0:5].mean().item() == SCORE_EXEC_ERROR_NORMAL, "Exec Error: SELECT should be -0.5"
    assert rewards[10:15].mean().item() == SCORE_EXEC_ERROR_NORMAL, "Exec Error: WHERE should be -0.5"

    # Test 4: V4 Exec Error - error token in SELECT and WHERE
    print("\n[Test 4: V4 Exec Error - Error token in SELECT and WHERE]")
    error_clauses = ['SELECT', 'WHERE']  # Error token appears in both
    rewards = build_v4_hierarchical_rewards(
        format_correct=True,
        exec_status='Unexecutable',
        error_clauses=error_clauses,
        causal_clauses=None,
        clause_token_positions=clause_positions,
        seq_len=20,
        response_start=0,
        response_end=15,
    )
    print(f"Error clauses: {error_clauses}")
    print(f"Rewards per token: {rewards.tolist()}")
    print(f"  SELECT tokens[0:5] (error): {rewards[0:5].tolist()} (expected: {SCORE_EXEC_ERROR_CAUSE})")
    print(f"  FROM tokens[5:10] (normal): {rewards[5:10].tolist()} (expected: {SCORE_EXEC_ERROR_NORMAL})")
    print(f"  WHERE tokens[10:15] (error): {rewards[10:15].tolist()} (expected: {SCORE_EXEC_ERROR_CAUSE})")
    assert rewards[0:5].mean().item() == SCORE_EXEC_ERROR_CAUSE, "Exec Error: SELECT should be -1.0"
    assert rewards[5:10].mean().item() == SCORE_EXEC_ERROR_NORMAL, "Exec Error: FROM should be -0.5"
    assert rewards[10:15].mean().item() == SCORE_EXEC_ERROR_CAUSE, "Exec Error: WHERE should be -1.0"

    # Test 5: V4 Mismatch - WHERE is causal
    print("\n[Test 5: V4 Mismatch - WHERE is causal, others normal]")
    causal_clauses = ['WHERE']
    rewards = build_v4_hierarchical_rewards(
        format_correct=True,
        exec_status='Mismatch',
        error_clauses=None,
        causal_clauses=causal_clauses,
        clause_token_positions=clause_positions,
        seq_len=20,
        response_start=0,
        response_end=15,
    )
    print(f"Causal clauses: {causal_clauses}")
    print(f"Rewards per token: {rewards.tolist()}")
    print(f"  SELECT tokens[0:5] (normal): {rewards[0:5].tolist()} (expected: {SCORE_MISMATCH_NORMAL})")
    print(f"  FROM tokens[5:10] (normal): {rewards[5:10].tolist()} (expected: {SCORE_MISMATCH_NORMAL})")
    print(f"  WHERE tokens[10:15] (causal): {rewards[10:15].tolist()} (expected: {SCORE_MISMATCH_CAUSE})")
    assert rewards[0:5].mean().item() == SCORE_MISMATCH_NORMAL, "Mismatch: SELECT should be +0.5"
    assert rewards[5:10].mean().item() == SCORE_MISMATCH_NORMAL, "Mismatch: FROM should be +0.5"
    assert rewards[10:15].mean().item() == SCORE_MISMATCH_CAUSE, "Mismatch: WHERE should be -0.5"

    # Test 6: V4 Mismatch - SELECT is causal
    print("\n[Test 6: V4 Mismatch - SELECT is causal, others normal]")
    causal_clauses = ['SELECT']
    rewards = build_v4_hierarchical_rewards(
        format_correct=True,
        exec_status='Mismatch',
        error_clauses=None,
        causal_clauses=causal_clauses,
        clause_token_positions=clause_positions,
        seq_len=20,
        response_start=0,
        response_end=15,
    )
    print(f"Causal clauses: {causal_clauses}")
    print(f"Rewards per token: {rewards.tolist()}")
    print(f"  SELECT tokens[0:5] (causal): {rewards[0:5].tolist()} (expected: {SCORE_MISMATCH_CAUSE})")
    print(f"  FROM tokens[5:10] (normal): {rewards[5:10].tolist()} (expected: {SCORE_MISMATCH_NORMAL})")
    print(f"  WHERE tokens[10:15] (normal): {rewards[10:15].tolist()} (expected: {SCORE_MISMATCH_NORMAL})")
    assert rewards[0:5].mean().item() == SCORE_MISMATCH_CAUSE, "Mismatch: SELECT should be -0.5"
    assert rewards[5:10].mean().item() == SCORE_MISMATCH_NORMAL, "Mismatch: FROM should be +0.5"
    assert rewards[10:15].mean().item() == SCORE_MISMATCH_NORMAL, "Mismatch: WHERE should be +0.5"

    # Test 6b: V4 Mismatch - Uniform scoring (different AST structure)
    print("\n[Test 6b: V4 Mismatch - Uniform (different structure)]")
    # causal_clauses = [] signals "different structure, use uniform"
    rewards = build_v4_hierarchical_rewards(
        format_correct=True,
        exec_status='Mismatch',
        error_clauses=None,
        causal_clauses=[],  # Empty = uniform scoring
        clause_token_positions=clause_positions,
        seq_len=20,
        response_start=0,
        response_end=15,
    )
    print(f"Causal clauses: [] (uniform)")
    print(f"Rewards per token: {rewards.tolist()}")
    print(f"  All clauses should get SCORE_MISMATCH_NORMAL={SCORE_MISMATCH_NORMAL}")
    assert rewards[0:5].mean().item() == SCORE_MISMATCH_NORMAL, "Uniform: SELECT should be +0.5"
    assert rewards[5:10].mean().item() == SCORE_MISMATCH_NORMAL, "Uniform: FROM should be +0.5"
    assert rewards[10:15].mean().item() == SCORE_MISMATCH_NORMAL, "Uniform: WHERE should be +0.5"

    # Test 7: V4 with Reasoning Part - Mismatch
    print("\n[Test 7: V4 Mismatch with Reasoning Part]")
    # Simulating: tokens 0-9 = reasoning, tokens 10-14 = SELECT, 15-19 = FROM, 20-24 = WHERE
    clause_positions_with_reasoning = {
        'SELECT': (10, 15),
        'FROM': (15, 20),
        'WHERE': (20, 25),
    }
    causal_clauses = ['WHERE']
    rewards = build_v4_hierarchical_rewards(
        format_correct=True,
        exec_status='Mismatch',
        error_clauses=None,
        causal_clauses=causal_clauses,
        clause_token_positions=clause_positions_with_reasoning,
        seq_len=30,
        response_start=0,
        response_end=25,
    )
    print(f"Causal clauses: {causal_clauses}")
    print(f"Rewards: reasoning[0:10]={rewards[0:10].tolist()}, SELECT[10:15]={rewards[10:15].tolist()}, FROM[15:20]={rewards[15:20].tolist()}, WHERE[20:25]={rewards[20:25].tolist()}")
    assert rewards[0:10].mean().item() == SCORE_MISMATCH_NORMAL, "Mismatch: Reasoning should be +0.5"
    assert rewards[10:15].mean().item() == SCORE_MISMATCH_NORMAL, "Mismatch: SELECT should be +0.5"
    assert rewards[15:20].mean().item() == SCORE_MISMATCH_NORMAL, "Mismatch: FROM should be +0.5"
    assert rewards[20:25].mean().item() == SCORE_MISMATCH_CAUSE, "Mismatch: WHERE should be -0.5"

    # Test 8: V4 with Reasoning Part - Exec Error
    print("\n[Test 8: V4 Exec Error with Reasoning Part]")
    error_clauses = ['FROM']
    rewards = build_v4_hierarchical_rewards(
        format_correct=True,
        exec_status='Unexecutable',
        error_clauses=error_clauses,
        causal_clauses=None,
        clause_token_positions=clause_positions_with_reasoning,
        seq_len=30,
        response_start=0,
        response_end=25,
    )
    print(f"Error clauses: {error_clauses}")
    print(f"Rewards: reasoning[0:10]={rewards[0:10].tolist()}, SELECT[10:15]={rewards[10:15].tolist()}, FROM[15:20]={rewards[15:20].tolist()}, WHERE[20:25]={rewards[20:25].tolist()}")
    assert rewards[0:10].mean().item() == SCORE_EXEC_ERROR_NORMAL, "Exec Error: Reasoning should be -0.5"
    assert rewards[10:15].mean().item() == SCORE_EXEC_ERROR_NORMAL, "Exec Error: SELECT should be -0.5"
    assert rewards[15:20].mean().item() == SCORE_EXEC_ERROR_CAUSE, "Exec Error: FROM should be -1.0"
    assert rewards[20:25].mean().item() == SCORE_EXEC_ERROR_NORMAL, "Exec Error: WHERE should be -0.5"

    print("\n" + "-" * 40)
    print("[V4 Test Complete - All assertions passed!]")


# =============================================================================
# V4-2: Reasoning Grounding + Clause-level Credit Assignment
# =============================================================================

def build_v42_rewards(
    format_correct: bool,
    exec_status: str,
    error_clauses: Optional[List[str]],
    causal_clauses: Optional[List[str]],
    clause_token_positions: Optional[Dict[str, Tuple[int, int]]],
    reasoning_token_positions: Optional[List[Tuple[int, int, str]]],
    seq_len: int,
    response_start: int = 0,
    response_end: Optional[int] = None,
    has_reasoning: bool = True,
) -> torch.Tensor:
    """
    V4-2: Build token-level rewards with reasoning grounding.

    Key differences from V4-1:
    1. Moderate reward range (±1.5 like V4-0)
    2. Reasoning sentences grounded to SQL clauses get same reward
    3. Empty reasoning treated as format error

    Score System (V4-2):
    | Status       | Match  | Cause | Normal |
    |--------------|--------|-------|--------|
    | Match        | +1.5   | -     | -      |
    | Mismatch     | -      | -0.5  | +0.5   |
    | Exec Error   | -      | -1.0  | -0.5   |
    | Format Error | -1.5   | -1.5  | -1.5   |
    | Empty Think  | -1.5   | -1.5  | -1.5   |

    Args:
        format_correct: Whether format is correct
        exec_status: 'Match', 'Mismatch', 'Unexecutable', 'Gold Error'
        error_clauses: List of clauses causing execution error
        causal_clauses: List of clause types causing result mismatch
        clause_token_positions: Per-clause token positions in SQL
        reasoning_token_positions: List of (start_token, end_token, clause_type) for reasoning sentences
        seq_len: Total sequence length
        response_start: Start token index of response
        response_end: End token index of response
        has_reasoning: Whether reasoning is non-empty

    Returns:
        Tensor of shape (seq_len,) with per-token rewards
    """
    if response_end is None:
        response_end = seq_len

    rewards = torch.zeros(seq_len, dtype=torch.float32)

    # =========================================================================
    # Case 0: Empty Reasoning - treat as format error
    # =========================================================================
    if not has_reasoning:
        rewards[response_start:response_end] = V42_SCORE_EMPTY_REASONING
        return rewards

    # =========================================================================
    # Case 1: Format Error - all tokens get FORMAT_ERROR score
    # =========================================================================
    if not format_correct:
        rewards[response_start:response_end] = V42_SCORE_FORMAT_ERROR
        return rewards

    # Build SQL token-to-clause assignment (each token belongs to one clause)
    sql_token_clause = {}
    if clause_token_positions:
        for clause_type, (start, end) in clause_token_positions.items():
            start = max(response_start, start)
            end = min(response_end, end)
            for token_idx in range(start, end):
                sql_token_clause[token_idx] = clause_type

    # V4-2: reasoning_token_positions is now List[Tuple[int, int, str]]
    # Each tuple is (start_token, end_token, clause_type) - one sentence per clause
    reasoning_sentences = []
    if reasoning_token_positions:
        for item in reasoning_token_positions:
            start, end, clause_type = item
            start = max(response_start, start)
            end = min(response_end, end)
            reasoning_sentences.append((start, end, clause_type))

    # =========================================================================
    # Case 2: Gold Error - treat as neutral (0)
    # =========================================================================
    if exec_status == 'Gold Error':
        rewards[response_start:response_end] = 0.0
        return rewards

    # =========================================================================
    # Case 3: Match - all tokens get MATCH score
    # =========================================================================
    if exec_status == 'Match':
        rewards[response_start:response_end] = V42_SCORE_MATCH
        return rewards

    # =========================================================================
    # Case 4: Exec Error - error clause gets CAUSE, others get NORMAL
    # =========================================================================
    if exec_status == 'Unexecutable':
        # Default: all tokens get normal penalty
        rewards[response_start:response_end] = V42_SCORE_EXEC_ERROR_NORMAL

        if error_clauses and clause_token_positions:
            error_set = set(error_clauses)

            # Penalize SQL tokens in error clauses
            for token_idx, clause_type in sql_token_clause.items():
                if clause_type in error_set:
                    rewards[token_idx] = V42_SCORE_EXEC_ERROR_CAUSE

            # Penalize reasoning SENTENCES grounded to error clauses
            # If sentence is about an error clause, entire sentence gets penalty
            for start, end, clause_type in reasoning_sentences:
                if clause_type in error_set:
                    rewards[start:end] = V42_SCORE_EXEC_ERROR_CAUSE

        return rewards

    # =========================================================================
    # Case 5: Mismatch - causal clause gets CAUSE, others get NORMAL
    # =========================================================================
    if exec_status == 'Mismatch':
        # Default: all tokens get normal (positive) reward
        rewards[response_start:response_end] = V42_SCORE_MISMATCH_NORMAL

        if causal_clauses and len(causal_clauses) > 0 and clause_token_positions:
            causal_set = set(causal_clauses)

            # Penalize SQL tokens in causal clauses
            for token_idx, clause_type in sql_token_clause.items():
                if clause_type in causal_set:
                    rewards[token_idx] = V42_SCORE_MISMATCH_CAUSE

            # Penalize reasoning SENTENCES grounded to causal clauses
            # If sentence is about a causal clause, entire sentence gets penalty
            for start, end, clause_type in reasoning_sentences:
                if clause_type in causal_set:
                    rewards[start:end] = V42_SCORE_MISMATCH_CAUSE

        return rewards

    # Default fallback
    rewards[response_start:response_end] = 0.0
    return rewards


def build_v44_rewards(
    format_correct: bool,
    exec_status: str,
    error_clauses: Optional[List[str]],
    causal_clauses: Optional[List[str]],
    clause_token_positions: Optional[Dict[str, Tuple[int, int]]],
    reasoning_token_positions: Optional[List[Tuple[int, int, str]]],
    seq_len: int,
    response_start: int = 0,
    response_end: Optional[int] = None,
    has_reasoning: bool = True,
) -> torch.Tensor:
    """
    V4-4: Build token-level rewards with reasoning grounding + lower mismatch normal.

    Key differences from V4-2:
    1. Mismatch normal reward lowered: 0.5 -> 0.1
    2. Reduces reward for "correct but wrong result" cases

    Score System (V4-4):
    | Status       | Match  | Cause | Normal |
    |--------------|--------|-------|--------|
    | Match        | +1.5   | -     | -      |
    | Mismatch     | -      | -0.5  | +0.1   |  <- Normal: 0.5 -> 0.1
    | Exec Error   | -      | -1.0  | -0.5   |
    | Format Error | -1.5   | -1.5  | -1.5   |
    | Empty Think  | -1.5   | -1.5  | -1.5   |
    """
    if response_end is None:
        response_end = seq_len

    rewards = torch.zeros(seq_len, dtype=torch.float32)

    # Case 0: Empty Reasoning
    if not has_reasoning:
        rewards[response_start:response_end] = V44_SCORE_EMPTY_REASONING
        return rewards

    # Case 1: Format Error
    if not format_correct:
        rewards[response_start:response_end] = V44_SCORE_FORMAT_ERROR
        return rewards

    # Build SQL token-to-clause assignment
    sql_token_clause = {}
    if clause_token_positions:
        for clause_type, (start, end) in clause_token_positions.items():
            start = max(response_start, start)
            end = min(response_end, end)
            for token_idx in range(start, end):
                sql_token_clause[token_idx] = clause_type

    # Reasoning sentences
    reasoning_sentences = []
    if reasoning_token_positions:
        for item in reasoning_token_positions:
            start, end, clause_type = item
            start = max(response_start, start)
            end = min(response_end, end)
            reasoning_sentences.append((start, end, clause_type))

    # Case 2: Gold Error
    if exec_status == 'Gold Error':
        rewards[response_start:response_end] = 0.0
        return rewards

    # Case 3: Match
    if exec_status == 'Match':
        rewards[response_start:response_end] = V44_SCORE_MATCH
        return rewards

    # Case 4: Exec Error
    if exec_status == 'Unexecutable':
        rewards[response_start:response_end] = V44_SCORE_EXEC_ERROR_NORMAL

        if error_clauses and clause_token_positions:
            error_set = set(error_clauses)

            for token_idx, clause_type in sql_token_clause.items():
                if clause_type in error_set:
                    rewards[token_idx] = V44_SCORE_EXEC_ERROR_CAUSE

            for start, end, clause_type in reasoning_sentences:
                if clause_type in error_set:
                    rewards[start:end] = V44_SCORE_EXEC_ERROR_CAUSE

        return rewards

    # Case 5: Mismatch - V4-4: lower normal reward (0.1 instead of 0.5)
    if exec_status == 'Mismatch':
        rewards[response_start:response_end] = V44_SCORE_MISMATCH_NORMAL  # 0.1

        if causal_clauses and len(causal_clauses) > 0 and clause_token_positions:
            causal_set = set(causal_clauses)

            for token_idx, clause_type in sql_token_clause.items():
                if clause_type in causal_set:
                    rewards[token_idx] = V44_SCORE_MISMATCH_CAUSE

            for start, end, clause_type in reasoning_sentences:
                if clause_type in causal_set:
                    rewards[start:end] = V44_SCORE_MISMATCH_CAUSE

        return rewards

    # Default fallback
    rewards[response_start:response_end] = 0.0
    return rewards


# =============================================================================
# V4-0 Uniform: Ablation - No clause-level credit assignment
# =============================================================================

def build_v40_uniform_rewards(
    format_correct: bool,
    exec_status: str,
    clause_token_positions: Optional[Dict[str, Tuple[int, int]]],
    seq_len: int,
    response_start: int = 0,
    response_end: Optional[int] = None,
    sql_start: Optional[int] = None,
) -> torch.Tensor:
    """
    V4-0 Uniform: Ablation version without clause-level credit assignment.

    Key difference from V4-0:
    - Mismatch/Exec Error: ALL clauses get the SAME reward (no differentiation)
    - This is essentially response-level RL, similar to GRPO

    Score System (V4-0 Uniform):
    | Status       | Reasoning | SQL (All Clauses) |
    |--------------|-----------|-------------------|
    | Match        | +1.5      | +1.5              |
    | Mismatch     | 0.0       | 0.0 (uniform)     |
    | Exec Error   | -0.75     | -0.75 (uniform)   |
    | Format Error | -1.5      | -1.5              |

    Args:
        format_correct: Whether format is correct
        exec_status: 'Match', 'Mismatch', 'Unexecutable', 'Gold Error'
        clause_token_positions: Per-clause token positions (not used for differentiation)
        seq_len: Total sequence length
        response_start: Start token index of response
        response_end: End token index of response
        sql_start: Start token index of SQL

    Returns:
        Tensor of shape (seq_len,) with per-token rewards
    """
    if response_end is None:
        response_end = seq_len

    if sql_start is None:
        sql_start = response_start

    rewards = torch.zeros(seq_len, dtype=torch.float32)

    # =========================================================================
    # Case 1: Format Error - all tokens get FORMAT_ERROR score
    # =========================================================================
    if not format_correct:
        rewards[response_start:response_end] = V40U_SCORE_FORMAT_ERROR
        return rewards

    # =========================================================================
    # Case 2: Exec Error - UNIFORM penalty to all tokens (no clause differentiation)
    # =========================================================================
    if exec_status == 'Unexecutable':
        rewards[response_start:response_end] = V40U_SCORE_EXEC_ERROR_UNIFORM
        return rewards

    # =========================================================================
    # Case 3: Gold Error - treat as neutral (0)
    # =========================================================================
    if exec_status == 'Gold Error':
        rewards[response_start:response_end] = 0.0
        return rewards

    # =========================================================================
    # Case 4: Match - all tokens get MATCH score
    # =========================================================================
    if exec_status == 'Match':
        rewards[response_start:response_end] = V40U_SCORE_MATCH
        return rewards

    # =========================================================================
    # Case 5: Mismatch - UNIFORM reward to all tokens (no clause differentiation)
    # =========================================================================
    if exec_status == 'Mismatch':
        rewards[response_start:response_end] = V40U_SCORE_MISMATCH_UNIFORM
        return rewards

    # Default fallback
    rewards[response_start:response_end] = 0.0
    return rewards


# =============================================================================
# V4-5: Ablation-based Clause Credit Assignment
# =============================================================================

"""
V4-5: Ablation Execution-based Clause Credit Assignment

Core idea:
1. On mismatch, measure each clause delta via ablation execution
2. Identify causal clauses by matching deltas to the gold-pred diff type
3. Apply differentiated per-clause rewards based on responsibility

Score System (V4-5):
| Status       | Match  | Cause          | Normal |
|--------------|--------|----------------|--------|
| Match        | +1.5   | -              | -      |
| Mismatch     | -      | -0.5 * resp    | +0.5   |
| Exec Error   | -      | -1.0           | -0.5   |
| Format Error | -1.5   | -1.5           | -1.5   |
| Empty Think  | -1.5   | -1.5           | -1.5   |

Responsibility-based reward:
- resp=1.0 → reward = 0.5 + (-1.0) * 1.0 = -0.5
- resp=0.8 → reward = 0.5 + (-1.0) * 0.8 = -0.3
- resp=0.5 → reward = 0.5 + (-1.0) * 0.5 = 0.0
- resp=0.0 → reward = 0.5 + (-1.0) * 0.0 = +0.5
"""

V45_SCORE_MATCH = 1.5
V45_SCORE_MISMATCH_BASE = 0.5        # Normal clause reward
V45_SCORE_MISMATCH_PENALTY = -1.0    # Max penalty for causal clause
V45_SCORE_EXEC_ERROR_NORMAL = -0.5
V45_SCORE_EXEC_ERROR_CAUSE = -1.0
V45_SCORE_FORMAT_ERROR = -1.5
V45_SCORE_EMPTY_REASONING = -1.5


def compute_v45_mismatch_reward(responsibility: float) -> float:
    """
    Compute responsibility-based mismatch reward.

    Args:
        responsibility: degree of responsibility for this clause (0..1)

    Returns:
        reward: V45_SCORE_MISMATCH_BASE + responsibility * V45_SCORE_MISMATCH_PENALTY
    """
    return V45_SCORE_MISMATCH_BASE + responsibility * V45_SCORE_MISMATCH_PENALTY


def build_v45_rewards(
    format_correct: bool,
    exec_status: str,
    error_clauses: Optional[List[str]],
    causal_clauses: Optional[List[str]],
    clause_responsibilities: Optional[Dict[str, float]],  # NEW: responsibility per clause
    clause_token_positions: Optional[Dict[str, Tuple[int, int]]],
    reasoning_token_positions: Optional[List[Tuple[int, int, str]]],
    seq_len: int,
    response_start: int = 0,
    response_end: Optional[int] = None,
    has_reasoning: bool = True,
) -> torch.Tensor:
    """
    V4-5: Build token-level rewards with ablation-based clause credit.

    Key features:
    1. Measure each clause delta via ablation execution
    2. Identify causal clauses by matching deltas to gold-pred diff
    3. Apply differentiated per-clause rewards based on responsibility

    Args:
        format_correct: Whether format is correct
        exec_status: 'Match', 'Mismatch', 'Unexecutable', 'Gold Error'
        error_clauses: List of clauses causing execution error
        causal_clauses: List of clause types causing result mismatch
        clause_responsibilities: Dict mapping clause -> responsibility (0~1)
        clause_token_positions: Per-clause token positions in SQL
        reasoning_token_positions: List of (start, end, clause_type) for reasoning
        seq_len: Total sequence length
        response_start: Start token index of response
        response_end: End token index of response
        has_reasoning: Whether reasoning is non-empty

    Returns:
        Tensor of shape (seq_len,) with per-token rewards
    """
    if response_end is None:
        response_end = seq_len

    rewards = torch.zeros(seq_len, dtype=torch.float32)

    # =========================================================================
    # Case 0: Empty Reasoning - treat as format error
    # =========================================================================
    if not has_reasoning:
        rewards[response_start:response_end] = V45_SCORE_EMPTY_REASONING
        return rewards

    # =========================================================================
    # Case 1: Format Error - all tokens get FORMAT_ERROR score
    # =========================================================================
    if not format_correct:
        rewards[response_start:response_end] = V45_SCORE_FORMAT_ERROR
        return rewards

    # Build SQL token-to-clause assignment
    sql_token_clause = {}
    if clause_token_positions:
        for clause_type, (start, end) in clause_token_positions.items():
            start = max(response_start, start)
            end = min(response_end, end)
            for token_idx in range(start, end):
                sql_token_clause[token_idx] = clause_type

    # Reasoning sentences
    reasoning_sentences = []
    if reasoning_token_positions:
        for item in reasoning_token_positions:
            start, end, clause_type = item
            start = max(response_start, start)
            end = min(response_end, end)
            reasoning_sentences.append((start, end, clause_type))

    # =========================================================================
    # Case 2: Gold Error - treat as neutral (0)
    # =========================================================================
    if exec_status == 'Gold Error':
        rewards[response_start:response_end] = 0.0
        return rewards

    # =========================================================================
    # Case 3: Match - all tokens get MATCH score
    # =========================================================================
    if exec_status == 'Match':
        rewards[response_start:response_end] = V45_SCORE_MATCH
        return rewards

    # =========================================================================
    # Case 4: Exec Error - error clause gets CAUSE, others get NORMAL
    # =========================================================================
    if exec_status == 'Unexecutable':
        # Default: all tokens get normal penalty
        rewards[response_start:response_end] = V45_SCORE_EXEC_ERROR_NORMAL

        if error_clauses and clause_token_positions:
            error_set = set(error_clauses)

            # Penalize SQL tokens in error clauses
            for token_idx, clause_type in sql_token_clause.items():
                if clause_type in error_set:
                    rewards[token_idx] = V45_SCORE_EXEC_ERROR_CAUSE

            # Penalize reasoning sentences grounded to error clauses
            for start, end, clause_type in reasoning_sentences:
                if clause_type in error_set:
                    rewards[start:end] = V45_SCORE_EXEC_ERROR_CAUSE

        return rewards

    # =========================================================================
    # Case 5: Mismatch - responsibility-based reward
    # =========================================================================
    if exec_status == 'Mismatch':
        # Default: all tokens get base reward (normal)
        rewards[response_start:response_end] = V45_SCORE_MISMATCH_BASE

        # Apply responsibility-based penalty if available
        if clause_responsibilities and clause_token_positions:
            # Compute reward for each clause based on responsibility
            clause_rewards = {}
            for clause_type in clause_token_positions.keys():
                resp = clause_responsibilities.get(clause_type, 0.0)
                clause_rewards[clause_type] = compute_v45_mismatch_reward(resp)

            # Apply clause-specific rewards to SQL tokens
            for token_idx, clause_type in sql_token_clause.items():
                if clause_type in clause_rewards:
                    rewards[token_idx] = clause_rewards[clause_type]

            # Apply clause-specific rewards to reasoning sentences
            for start, end, clause_type in reasoning_sentences:
                if clause_type in clause_rewards:
                    rewards[start:end] = clause_rewards[clause_type]

        # Fallback: binary causal/normal if no responsibilities but have causal_clauses
        elif causal_clauses and len(causal_clauses) > 0 and clause_token_positions:
            causal_set = set(causal_clauses)
            causal_reward = compute_v45_mismatch_reward(1.0)  # Full penalty for causal

            for token_idx, clause_type in sql_token_clause.items():
                if clause_type in causal_set:
                    rewards[token_idx] = causal_reward

            for start, end, clause_type in reasoning_sentences:
                if clause_type in causal_set:
                    rewards[start:end] = causal_reward

        return rewards

    # Default fallback
    rewards[response_start:response_end] = 0.0
    return rewards


def test_v45_reward_builder():
    """Test V4-5 reward builder with ablation-based credit."""

    print("=" * 80)
    print(" V4-5 Reward Builder Test (Ablation-based) ")
    print("=" * 80)

    clause_positions = {
        'SELECT': (20, 25),
        'FROM': (25, 30),
        'WHERE': (30, 35),
    }

    reasoning_positions = [
        (0, 5, 'SELECT'),
        (5, 10, 'FROM'),
        (10, 20, 'WHERE'),
    ]

    # Test 1: Match
    print("\n[Test 1: V4-5 Match]")
    rewards = build_v45_rewards(
        format_correct=True,
        exec_status='Match',
        error_clauses=None,
        causal_clauses=None,
        clause_responsibilities=None,
        clause_token_positions=clause_positions,
        reasoning_token_positions=reasoning_positions,
        seq_len=40,
        response_start=0,
        response_end=35,
        has_reasoning=True,
    )
    print(f"All tokens should be {V45_SCORE_MATCH}")
    print(f"Mean reward: {rewards[0:35].mean().item():.2f}")
    assert rewards[0:35].mean().item() == V45_SCORE_MATCH

    # Test 2: Mismatch with responsibility
    print("\n[Test 2: V4-5 Mismatch - Responsibility-based]")
    responsibilities = {
        'SELECT': 0.0,   # Not responsible
        'FROM': 0.0,     # Not responsible
        'WHERE': 0.8,    # 80% responsible
    }
    rewards = build_v45_rewards(
        format_correct=True,
        exec_status='Mismatch',
        error_clauses=None,
        causal_clauses=['WHERE'],
        clause_responsibilities=responsibilities,
        clause_token_positions=clause_positions,
        reasoning_token_positions=reasoning_positions,
        seq_len=40,
        response_start=0,
        response_end=35,
        has_reasoning=True,
    )

    expected_where_reward = compute_v45_mismatch_reward(0.8)
    expected_normal_reward = compute_v45_mismatch_reward(0.0)

    print(f"SELECT/FROM (resp=0.0): expected={expected_normal_reward:.2f}")
    print(f"  Reasoning SELECT[0:5]: {rewards[0:5].mean().item():.2f}")
    print(f"  Reasoning FROM[5:10]: {rewards[5:10].mean().item():.2f}")
    print(f"  SQL SELECT[20:25]: {rewards[20:25].mean().item():.2f}")
    print(f"  SQL FROM[25:30]: {rewards[25:30].mean().item():.2f}")

    print(f"WHERE (resp=0.8): expected={expected_where_reward:.2f}")
    print(f"  Reasoning WHERE[10:20]: {rewards[10:20].mean().item():.2f}")
    print(f"  SQL WHERE[30:35]: {rewards[30:35].mean().item():.2f}")

    assert abs(rewards[0:5].mean().item() - expected_normal_reward) < 0.01
    assert abs(rewards[10:20].mean().item() - expected_where_reward) < 0.01
    assert abs(rewards[30:35].mean().item() - expected_where_reward) < 0.01

    # Test 3: Mismatch with full responsibility
    print("\n[Test 3: V4-5 Mismatch - Full responsibility on WHERE]")
    responsibilities = {
        'SELECT': 0.0,
        'FROM': 0.0,
        'WHERE': 1.0,  # 100% responsible
    }
    rewards = build_v45_rewards(
        format_correct=True,
        exec_status='Mismatch',
        error_clauses=None,
        causal_clauses=['WHERE'],
        clause_responsibilities=responsibilities,
        clause_token_positions=clause_positions,
        reasoning_token_positions=reasoning_positions,
        seq_len=40,
        response_start=0,
        response_end=35,
        has_reasoning=True,
    )

    full_penalty_reward = compute_v45_mismatch_reward(1.0)
    print(f"WHERE (resp=1.0): expected={full_penalty_reward:.2f}")
    print(f"  SQL WHERE[30:35]: {rewards[30:35].mean().item():.2f}")
    assert abs(rewards[30:35].mean().item() - full_penalty_reward) < 0.01

    # Test 4: Mismatch with distributed responsibility
    print("\n[Test 4: V4-5 Mismatch - Distributed responsibility]")
    responsibilities = {
        'SELECT': 0.2,   # 20%
        'FROM': 0.3,     # 30%
        'WHERE': 0.5,    # 50%
    }
    rewards = build_v45_rewards(
        format_correct=True,
        exec_status='Mismatch',
        error_clauses=None,
        causal_clauses=['SELECT', 'FROM', 'WHERE'],
        clause_responsibilities=responsibilities,
        clause_token_positions=clause_positions,
        reasoning_token_positions=reasoning_positions,
        seq_len=40,
        response_start=0,
        response_end=35,
        has_reasoning=True,
    )

    print(f"SELECT (resp=0.2): expected={compute_v45_mismatch_reward(0.2):.2f}, got={rewards[20:25].mean().item():.2f}")
    print(f"FROM (resp=0.3): expected={compute_v45_mismatch_reward(0.3):.2f}, got={rewards[25:30].mean().item():.2f}")
    print(f"WHERE (resp=0.5): expected={compute_v45_mismatch_reward(0.5):.2f}, got={rewards[30:35].mean().item():.2f}")

    assert abs(rewards[20:25].mean().item() - compute_v45_mismatch_reward(0.2)) < 0.01
    assert abs(rewards[25:30].mean().item() - compute_v45_mismatch_reward(0.3)) < 0.01
    assert abs(rewards[30:35].mean().item() - compute_v45_mismatch_reward(0.5)) < 0.01

    # Test 5: Exec Error
    print("\n[Test 5: V4-5 Exec Error]")
    rewards = build_v45_rewards(
        format_correct=True,
        exec_status='Unexecutable',
        error_clauses=['FROM'],
        causal_clauses=None,
        clause_responsibilities=None,
        clause_token_positions=clause_positions,
        reasoning_token_positions=reasoning_positions,
        seq_len=40,
        response_start=0,
        response_end=35,
        has_reasoning=True,
    )
    print(f"FROM (error): {rewards[25:30].mean().item():.2f} (expected: {V45_SCORE_EXEC_ERROR_CAUSE})")
    print(f"Others (normal): {rewards[20:25].mean().item():.2f} (expected: {V45_SCORE_EXEC_ERROR_NORMAL})")

    assert rewards[25:30].mean().item() == V45_SCORE_EXEC_ERROR_CAUSE
    assert rewards[20:25].mean().item() == V45_SCORE_EXEC_ERROR_NORMAL

    print("\n" + "-" * 40)
    print("[V4-5 Test Complete - All assertions passed!]")


def test_v40_uniform_reward_builder():
    """Test V4-0 Uniform reward builder (ablation without clause-level credit)."""

    print("=" * 80)
    print(" V4-0 Uniform Reward Builder Test (Ablation) ")
    print("=" * 80)

    clause_positions = {
        'SELECT': (10, 15),
        'FROM': (15, 20),
        'WHERE': (20, 25),
    }

    # Test 1: Match - all tokens get +1.5
    print("\n[Test 1: V4-0 Uniform Match]")
    rewards = build_v40_uniform_rewards(
        format_correct=True,
        exec_status='Match',
        clause_token_positions=clause_positions,
        seq_len=30,
        response_start=0,
        response_end=25,
        sql_start=10,
    )
    print(f"All tokens should be {V40U_SCORE_MATCH}")
    print(f"Mean reward: {rewards[0:25].mean().item():.2f}")
    assert rewards[0:25].mean().item() == V40U_SCORE_MATCH

    # Test 2: Mismatch - all tokens get UNIFORM (+0.5, same as V4-0 normal)
    print("\n[Test 2: V4-0 Uniform Mismatch]")
    rewards = build_v40_uniform_rewards(
        format_correct=True,
        exec_status='Mismatch',
        clause_token_positions=clause_positions,
        seq_len=30,
        response_start=0,
        response_end=25,
        sql_start=10,
    )
    print(f"All tokens should be {V40U_SCORE_MISMATCH_UNIFORM} (uniform, no cause penalty)")
    print(f"Reasoning[0:10]: {rewards[0:10].mean().item():.2f}")
    print(f"SQL SELECT[10:15]: {rewards[10:15].mean().item():.2f}")
    print(f"SQL FROM[15:20]: {rewards[15:20].mean().item():.2f}")
    print(f"SQL WHERE[20:25]: {rewards[20:25].mean().item():.2f}")
    # All should be the same (uniform)
    assert rewards[0:10].mean().item() == V40U_SCORE_MISMATCH_UNIFORM
    assert rewards[10:15].mean().item() == V40U_SCORE_MISMATCH_UNIFORM
    assert rewards[15:20].mean().item() == V40U_SCORE_MISMATCH_UNIFORM
    assert rewards[20:25].mean().item() == V40U_SCORE_MISMATCH_UNIFORM

    # Test 3: Exec Error - all tokens get UNIFORM (-0.5, same as V4-0 normal)
    print("\n[Test 3: V4-0 Uniform Exec Error]")
    rewards = build_v40_uniform_rewards(
        format_correct=True,
        exec_status='Unexecutable',
        clause_token_positions=clause_positions,
        seq_len=30,
        response_start=0,
        response_end=25,
        sql_start=10,
    )
    print(f"All tokens should be {V40U_SCORE_EXEC_ERROR_UNIFORM} (uniform, no cause penalty)")
    print(f"Reasoning[0:10]: {rewards[0:10].mean().item():.2f}")
    print(f"SQL SELECT[10:15]: {rewards[10:15].mean().item():.2f}")
    print(f"SQL FROM[15:20]: {rewards[15:20].mean().item():.2f}")
    print(f"SQL WHERE[20:25]: {rewards[20:25].mean().item():.2f}")
    # All should be the same (uniform)
    assert rewards[0:25].mean().item() == V40U_SCORE_EXEC_ERROR_UNIFORM

    # Test 4: Format Error
    print("\n[Test 4: V4-0 Uniform Format Error]")
    rewards = build_v40_uniform_rewards(
        format_correct=False,
        exec_status='Match',
        clause_token_positions=clause_positions,
        seq_len=30,
        response_start=0,
        response_end=25,
        sql_start=10,
    )
    print(f"All tokens should be {V40U_SCORE_FORMAT_ERROR}")
    print(f"Mean reward: {rewards[0:25].mean().item():.2f}")
    assert rewards[0:25].mean().item() == V40U_SCORE_FORMAT_ERROR

    print("\n" + "-" * 40)
    print("[V4-0 Uniform Test Complete - All assertions passed!]")


def test_v42_reward_builder():
    """Test V4-2 reward builder with reasoning grounding."""

    print("=" * 80)
    print(" V4-2 Reward Builder Test (Reasoning Grounding) ")
    print("=" * 80)

    # Simulating:
    # - tokens 0-19: reasoning
    # - tokens 20-24: SELECT
    # - tokens 25-29: FROM
    # - tokens 30-34: WHERE
    clause_positions = {
        'SELECT': (20, 25),
        'FROM': (25, 30),
        'WHERE': (30, 35),
    }

    # V4-2: Reasoning grounding as List[Tuple[int, int, str]]
    # Each sentence is mapped to ONE clause
    # - sentence at tokens 0-5 mentions SELECT
    # - sentence at tokens 5-10 mentions FROM
    # - sentence at tokens 10-20 mentions WHERE
    reasoning_positions = [
        (0, 5, 'SELECT'),
        (5, 10, 'FROM'),
        (10, 20, 'WHERE'),
    ]

    # Test 1: Match - all tokens get +1.5
    print("\n[Test 1: V4-2 Match]")
    rewards = build_v42_rewards(
        format_correct=True,
        exec_status='Match',
        error_clauses=None,
        causal_clauses=None,
        clause_token_positions=clause_positions,
        reasoning_token_positions=reasoning_positions,
        seq_len=40,
        response_start=0,
        response_end=35,
        has_reasoning=True,
    )
    print(f"All tokens should be {V42_SCORE_MATCH}")
    print(f"Reasoning[0:20]: mean={rewards[0:20].mean().item():.2f}")
    print(f"SQL[20:35]: mean={rewards[20:35].mean().item():.2f}")
    assert rewards[0:35].mean().item() == V42_SCORE_MATCH

    # Test 2: Empty reasoning - treated as format error
    print("\n[Test 2: V4-2 Empty Reasoning]")
    rewards = build_v42_rewards(
        format_correct=True,
        exec_status='Match',
        error_clauses=None,
        causal_clauses=None,
        clause_token_positions=clause_positions,
        reasoning_token_positions=None,
        seq_len=40,
        response_start=0,
        response_end=35,
        has_reasoning=False,  # Empty reasoning!
    )
    print(f"All tokens should be {V42_SCORE_EMPTY_REASONING}")
    print(f"Mean reward: {rewards[0:35].mean().item():.2f}")
    assert rewards[0:35].mean().item() == V42_SCORE_EMPTY_REASONING

    # Test 3: Mismatch with WHERE as causal
    print("\n[Test 3: V4-2 Mismatch - WHERE causal]")
    rewards = build_v42_rewards(
        format_correct=True,
        exec_status='Mismatch',
        error_clauses=None,
        causal_clauses=['WHERE'],
        clause_token_positions=clause_positions,
        reasoning_token_positions=reasoning_positions,
        seq_len=40,
        response_start=0,
        response_end=35,
        has_reasoning=True,
    )
    print(f"Reasoning SELECT/FROM[0:10] (normal): {rewards[0:10].mean().item():.2f} (expected: {V42_SCORE_MISMATCH_NORMAL})")
    print(f"Reasoning WHERE[10:20] (causal): {rewards[10:20].mean().item():.2f} (expected: {V42_SCORE_MISMATCH_CAUSE})")
    print(f"SQL SELECT[20:25] (normal): {rewards[20:25].mean().item():.2f} (expected: {V42_SCORE_MISMATCH_NORMAL})")
    print(f"SQL FROM[25:30] (normal): {rewards[25:30].mean().item():.2f} (expected: {V42_SCORE_MISMATCH_NORMAL})")
    print(f"SQL WHERE[30:35] (causal): {rewards[30:35].mean().item():.2f} (expected: {V42_SCORE_MISMATCH_CAUSE})")

    # Both reasoning and SQL tokens for WHERE should get cause penalty
    assert rewards[10:20].mean().item() == V42_SCORE_MISMATCH_CAUSE, "Reasoning WHERE should be causal"
    assert rewards[30:35].mean().item() == V42_SCORE_MISMATCH_CAUSE, "SQL WHERE should be causal"
    # Non-causal clauses should get normal
    assert rewards[0:10].mean().item() == V42_SCORE_MISMATCH_NORMAL, "Reasoning SELECT/FROM should be normal"
    assert rewards[20:30].mean().item() == V42_SCORE_MISMATCH_NORMAL, "SQL SELECT/FROM should be normal"

    # Test 4: Exec Error with FROM as cause
    print("\n[Test 4: V4-2 Exec Error - FROM causal]")
    rewards = build_v42_rewards(
        format_correct=True,
        exec_status='Unexecutable',
        error_clauses=['FROM'],
        causal_clauses=None,
        clause_token_positions=clause_positions,
        reasoning_token_positions=reasoning_positions,
        seq_len=40,
        response_start=0,
        response_end=35,
        has_reasoning=True,
    )
    print(f"Reasoning SELECT[0:5] (normal): {rewards[0:5].mean().item():.2f} (expected: {V42_SCORE_EXEC_ERROR_NORMAL})")
    print(f"Reasoning FROM[5:10] (causal): {rewards[5:10].mean().item():.2f} (expected: {V42_SCORE_EXEC_ERROR_CAUSE})")
    print(f"Reasoning WHERE[10:20] (normal): {rewards[10:20].mean().item():.2f} (expected: {V42_SCORE_EXEC_ERROR_NORMAL})")
    print(f"SQL SELECT[20:25] (normal): {rewards[20:25].mean().item():.2f} (expected: {V42_SCORE_EXEC_ERROR_NORMAL})")
    print(f"SQL FROM[25:30] (causal): {rewards[25:30].mean().item():.2f} (expected: {V42_SCORE_EXEC_ERROR_CAUSE})")
    print(f"SQL WHERE[30:35] (normal): {rewards[30:35].mean().item():.2f} (expected: {V42_SCORE_EXEC_ERROR_NORMAL})")

    # Both reasoning and SQL tokens for FROM should get cause penalty
    assert rewards[5:10].mean().item() == V42_SCORE_EXEC_ERROR_CAUSE, "Reasoning FROM should be causal"
    assert rewards[25:30].mean().item() == V42_SCORE_EXEC_ERROR_CAUSE, "SQL FROM should be causal"

    print("\n" + "-" * 40)
    print("[V4-2 Test Complete - All assertions passed!]")


if __name__ == "__main__":
    test_reward_builder()
    print("\n" + "=" * 80 + "\n")
    test_v4_reward_builder()
    print("\n" + "=" * 80 + "\n")
    test_v42_reward_builder()
