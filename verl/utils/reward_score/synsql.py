import re
import os
import sys
sys.path.append('..')
from typing import Dict, Tuple, Optional, List, Set, Union
from func_timeout import func_timeout, FunctionTimedOut
from collections import defaultdict

try:
    from .exec_eval import eval_exec_match
    from .clause_extractor import extract_clauses, get_clause_positions, CLAUSE_TYPES, find_different_clauses
    from .clause_credit import compute_clause_credits, compute_weighted_credit, credit_to_reward
    from .token_mapper import map_response_clauses_to_tokens
    from .reward_builder import (
        build_token_rewards, build_hierarchical_token_rewards, build_v4_hierarchical_rewards,
        compute_v4_error_penalty_clauses, build_v45_rewards,
        V45_SCORE_MATCH, V45_SCORE_MISMATCH_BASE, V45_SCORE_MISMATCH_PENALTY,
        V45_SCORE_EXEC_ERROR_NORMAL, V45_SCORE_EXEC_ERROR_CAUSE, V45_SCORE_FORMAT_ERROR,
        V45_SCORE_EMPTY_REASONING, compute_v45_mismatch_reward
    )
    from .error_parser import analyze_execution_error, analyze_execution_error_v4, analyze_execution_error_v45
    from .causal_analyzer import find_causal_clauses, find_causal_clauses_v4
    from .result_comparator import analyze_mismatch
    # removed: ablation_analysis
    # removed: ablation_analysis_v47
    # removed: ablation_analysis_v48
    from .clause_level_analyzer import analyze_mismatch_v49
except ImportError:
    from exec_eval import eval_exec_match
    from clause_extractor import extract_clauses, get_clause_positions, CLAUSE_TYPES, find_different_clauses
    from clause_credit import compute_clause_credits, compute_weighted_credit, credit_to_reward
    from token_mapper import map_response_clauses_to_tokens
    from reward_builder import (
        build_token_rewards, build_hierarchical_token_rewards, build_v4_hierarchical_rewards,
        compute_v4_error_penalty_clauses, build_v45_rewards,
        V45_SCORE_MATCH, V45_SCORE_MISMATCH_BASE, V45_SCORE_MISMATCH_PENALTY,
        V45_SCORE_EXEC_ERROR_NORMAL, V45_SCORE_EXEC_ERROR_CAUSE, V45_SCORE_FORMAT_ERROR,
        V45_SCORE_EMPTY_REASONING, compute_v45_mismatch_reward
    )
    from error_parser import analyze_execution_error, analyze_execution_error_v4, analyze_execution_error_v45
    from causal_analyzer import find_causal_clauses, find_causal_clauses_v4
    from result_comparator import analyze_mismatch
    # removed: ablation_analysis
    # removed: ablation_analysis_v47
    # removed: ablation_analysis_v48
    from clause_level_analyzer import analyze_mismatch_v49
import signal

# ============================================================================
# V4: Execution-based Segment Credit Assignment
#
# Key Idea: Use execution results to identify problematic clauses:
# - Execution Error: Parse error message to find error-causing clause
# - Mismatch: Test clause replacements to find causal clauses
# ============================================================================

# Database paths for different data sources
DB_PATHS = {
    'synsql': os.environ.get('SYNSQL_DB_PATH', 'data/databases'),
    'bird': os.environ.get('BIRD_TRAIN_DB_PATH', 'data/bird/train_databases'),
    'bird_dev': os.environ.get('BIRD_DEV_DB_PATH', 'data/bird/dev_databases'),
}

def get_db_path(db_name: str, data_source: str = 'synsql') -> str:
    """Get database path based on data source.

    Args:
        db_name: Database name (e.g., 'movie_platform')
        data_source: 'synsql', 'bird', or 'bird_dev'

    Returns:
        Full path to the SQLite database file
    """
    # Normalize data_source
    if 'bird' in data_source.lower():
        if 'dev' in data_source.lower():
            base_path = DB_PATHS['bird_dev']
        else:
            base_path = DB_PATHS['bird']
    else:
        base_path = DB_PATHS['synsql']

    return os.path.join(base_path, db_name, f'{db_name}.sqlite')


def extract_solution(solution_str: str) -> Tuple[Optional[str], Optional[str], str]:
    """Extracts the final answer from the model's response string.

    Supports multiple chat template formats:
    - Qwen: <|im_start|>assistant
    - Llama 3.1: <|start_header_id|>assistant<|end_header_id|>
    - Mistral: [/INST]
    """
    if "Assistant:" in solution_str:
        processed_str = solution_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        # Qwen format
        processed_str = solution_str.split("<|im_start|>assistant", 1)[1]
    elif "<|start_header_id|>assistant<|end_header_id|>" in solution_str:
        # Llama 3.1 format
        processed_str = solution_str.split("<|start_header_id|>assistant<|end_header_id|>", 1)[1]
    elif "[/INST]" in solution_str:
        # Mistral format
        processed_str = solution_str.split("[/INST]", 1)[1]
    else:
        print("[Error] Failed to locate model response header")
        return None, None, solution_str

    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
    think_pattern = r'<think>(.*?)</think>'
    think_matches = list(re.finditer(think_pattern, processed_str, re.DOTALL))

    if not think_matches:
        print("[Error] No valid think tags found")
        final_think = None
    else:
        final_think = think_matches[-1].group(1).strip()

    if not matches:
        print("[Error] No valid answer tags found")
        return None, final_think, processed_str

    final_answer = matches[-1].group(1).strip()
    return final_answer, final_think, processed_str

def parse_sql_from_answer(answer_text: str) -> Optional[str]:
    """Parses SQL from the model's answer text."""
    sql_pattern = r'```sql(.*?)```'
    matches = list(re.finditer(sql_pattern, answer_text, re.DOTALL))

    if not matches:
        print("[Error] No valid SQL tags found")
        return None

    print(f"[Parsed SQL]: {matches[-1].group(1).strip()}")
    return matches[-1].group(1).strip()

def validate_response_structure(answer_str: str, processed_str: str) -> Tuple[Optional[str], bool]:
    """Performs comprehensive validation of response structure."""
    print("\n[Structure Validation]")
    validation_passed = True

    tags = {
        'think_start': ('<think>', 1),
        'think_end': ('</think>', 1),
        'answer_start': ('<answer>', 1),
        'answer_end': ('</answer>', 1)
    }

    positions = {}
    for tag_name, (tag_str, expected_count) in tags.items():
        count = processed_str.count(tag_str)
        positions[tag_name] = pos = processed_str.find(tag_str)
        print(f"  {tag_str}: count={count}, position={pos}")

        if count != expected_count:
            print(f"  [Error] {tag_str} appears {count} times (expected {expected_count})")
            validation_passed = False

    if (positions['think_start'] > positions['think_end'] or
        positions['think_end'] > positions['answer_start'] or
        positions['answer_start'] > positions['answer_end']):
        print("  [Error] Incorrect tag order")
        validation_passed = False
    else:
        print("Tag sequence validation passed")

    if validation_passed:
        pred_sql = parse_sql_from_answer(answer_str)
        if not pred_sql:
            validation_passed = False
    else:
        pred_sql = None

    return pred_sql, validation_passed


# ============================================================================
# Clause-level Credit Assignment Functions
# ============================================================================

def compute_clause_level_credit(pred_sql: str, gold_sql: str) -> Tuple[float, Dict]:
    """
    Compute clause-level F1 credit for mismatch cases.

    Returns:
        credit_score: Float (weighted average mapped to reward range)
        details: Dict with per-clause F1 scores
    """
    # Compute per-clause F1 scores
    clause_credits, credit_details = compute_clause_credits(pred_sql, gold_sql)

    # Compute weighted average credit
    weighted_credit = compute_weighted_credit(clause_credits)

    # Map to reward range [-3, +1]
    credit_score = credit_to_reward(weighted_credit, min_reward=-3.0, max_reward=1.0)

    details = {
        'clause_credits': clause_credits,
        'credit_details': credit_details,
        'weighted_credit': weighted_credit,
        'credit_score': credit_score,
    }

    return credit_score, details



def compute_score(solution_str: str,
                 ground_truth: Dict[str, str],
                 format_reward: int = 1,
                 tokenizer=None,
                 return_token_rewards: bool = False) -> Union[float, Tuple[float, dict]]:
    """
    Computes comprehensive score for model response.

    V2 Modification: Uses clause-level F1 credit for mismatch cases.
    Optionally returns token-level rewards for per-clause credit assignment.

    Args:
        solution_str: Raw model response string
        ground_truth: Dictionary containing ground truth data
        format_reward: Points awarded/deducted for format correctness
        tokenizer: Optional tokenizer for token-level rewards
        return_token_rewards: Whether to return token-level reward details

    Returns:
        total_score: Total score (sum of all rewards)
        or (total_score, details) if return_token_rewards=True
    """
    FORMAT_REWARD = 1
    EXEC_REWARD = 2
    RESULT_REWARD = 3
    LIMIT_LENGTH = 2048

    total_score = 0
    print("\n" + "="*80)
    print(" Processing New NL2SQL Sample [V2: Clause Credit] ".center(80, '='))

    # Parse ground truth data
    db_name = ground_truth.get('db_id', '').replace('\n', '').strip()
    gold_sql = re.sub(r'\s+', ' ', ground_truth.get('sql', ''))

    # Extract model answer
    answer_text, think_text, processed_str = extract_solution(solution_str)
    print(f"\n[Model's Response] {processed_str[:200]}...")

    # Format Reward
    pred_sql, format_correct = validate_response_structure(answer_text, processed_str)
    format_score = FORMAT_REWARD if format_correct else -abs(FORMAT_REWARD)
    print(f"\n[Format validation] {'PASS' if format_correct else 'FAIL'}")
    print(f"[Format score]: {format_score}")

    db_path = os.path.join(os.environ.get('SYNSQL_DB_PATH', 'data/databases'), db_name, db_name + '.sqlite')

    exec_score = 0
    result_score = 0
    clause_credit_details = None
    exec_status = None

    if format_correct and pred_sql:
        pred_sql = re.sub(r'\s+', ' ', pred_sql)
        print(f"[DB NAME]: {db_name}")
        print(f"[Gold SQL]: {gold_sql}")
        print(f"[Pred SQL]: {pred_sql}")

        try:
            exec_status = func_timeout(
                timeout=30,
                func=eval_exec_match,
                args=(db_path, pred_sql, gold_sql),
                kwargs={
                    'plug_value': False,
                    'keep_distinct': False,
                    'progress_bar_for_each_datapoint': False
                }
            )
        except FunctionTimedOut:
            exec_status = 'Unexecutable'
        print(f"[Exec status]: {exec_status}")

        if exec_status == 'Unexecutable':
            exec_score = -abs(EXEC_REWARD)
            result_score = 0
        elif exec_status == 'Gold Error':
            exec_score = 0
            result_score = 0
        elif exec_status == 'Mismatch':
            exec_score = EXEC_REWARD
            # V2 CHANGE: Use clause-level F1 credit instead of fixed -3
            result_score, clause_credit_details = compute_clause_level_credit(pred_sql, gold_sql)
            print(f"[Clause Credit] weighted={clause_credit_details['weighted_credit']:.3f}, credit={result_score:.3f}")
            print("  Per-clause F1 scores:")
            for clause_type, f1 in clause_credit_details['clause_credits'].items():
                if clause_credit_details['credit_details'][clause_type]['tp'] > 0 or \
                   clause_credit_details['credit_details'][clause_type]['fp'] > 0 or \
                   clause_credit_details['credit_details'][clause_type]['fn'] > 0:
                    detail = clause_credit_details['credit_details'][clause_type]
                    print(f"    - {clause_type}: F1={f1:.3f} (TP={detail['tp']}, FP={detail['fp']}, FN={detail['fn']})")
        elif exec_status == 'Match':
            exec_score = EXEC_REWARD
            result_score = RESULT_REWARD

    # Length Reward (only for Match)
    length_score = 0
    if format_correct and pred_sql:
        try:
            if exec_status == 'Match':
                pos_length = len(think_text) + len(answer_text)
                if pos_length <= LIMIT_LENGTH:
                    sql_in_answer_sub_score = len(pred_sql) / len(answer_text)
                    length_sub_score = pos_length / LIMIT_LENGTH * 0.5
                    length_score = length_sub_score + sql_in_answer_sub_score
                else:
                    sql_in_answer_sub_score = len(pred_sql) / len(answer_text)
                    length_score = 0.5 + sql_in_answer_sub_score
        except:
            length_score = 0

    total_score = format_score + exec_score + result_score + length_score

    print("\n" + "-"*80)
    print(f" Final Score [V2: Clause Credit] ".center(80, '-'))
    print(f" -- Format Score: {format_score}")
    print(f" -- Exec Score: {exec_score}")
    print(f" -- Result Score: {result_score:.3f}" + (" (Clause Credit)" if clause_credit_details else ""))
    print(f" -- Length Score: {length_score:.3f}")
    print(f" -- Total Score: {total_score:.3f}")
    print("="*80 + "\n")

    if return_token_rewards:
        details = {
            'format_correct': format_correct,
            'exec_status': exec_status,
            'clause_credits': clause_credit_details['clause_credits'] if clause_credit_details else None,
            'clause_credit_details': clause_credit_details,
            'pred_sql': pred_sql,
            'gold_sql': gold_sql,
            'processed_str': processed_str,
        }
        return total_score, details

    return total_score

def compute_clause_level_score(
    solution_str: str,
    ground_truth: Dict[str, str],
    tokenizer,
    seq_len: int,
    response_start: int = 0,
    db_path: Optional[str] = None,
    data_source: str = 'synsql',
) -> Tuple[float, 'torch.Tensor', Dict]:
    """
    EXPO-SQL: Clause-level Clause Credit Assignment (Stage 1: Rule-based + Stage 2: Incremental).

    Key innovation:
    - Stage 1: Certain diff types (row_order_diff, row_dedup_diff) are mapped directly via rule-based heuristics (fast, high precision)
    - Stage 2: Uncertain diff types (row_subset, row_disjoint) are resolved via clause-wise incremental execution

    Best of both worlds: fast for easy cases, precise for hard cases.
    """
    import torch

    print("\n" + "="*80)
    print(" Processing NL2SQL [EXPO-SQL: Clause-level] ".center(80, '='))

    # Parse ground truth data
    db_name = ground_truth.get('db_id', '').replace('\n', '').strip()
    gold_sql = re.sub(r'\s+', ' ', ground_truth.get('sql', ''))

    if db_path is None:
        db_path = get_db_path(db_name, data_source)

    # Extract model answer
    answer_text, think_text, processed_str = extract_solution(solution_str)
    print(f"\n[Model's Full Response]\n{processed_str}")

    # Check if reasoning is sufficient
    MIN_REASONING_CHARS = 20
    if think_text is not None:
        think_text_stripped = think_text.strip()
        has_reasoning = len(think_text_stripped) >= MIN_REASONING_CHARS
    else:
        has_reasoning = False

    # Format Reward
    pred_sql, format_correct = validate_response_structure(answer_text, processed_str)
    format_score = 0.0 if format_correct else V45_SCORE_FORMAT_ERROR
    print(f"\n[Format validation] {'PASS' if format_correct else 'FAIL'}")
    print(f"[Has Reasoning] {has_reasoning}")

    # Initialize results
    exec_score = 0.0
    result_score = 0.0
    error_clauses = None
    causal_clauses = None
    clause_responsibilities = None
    exec_status = None
    clause_token_positions = None
    reasoning_token_positions = None
    error_msg = None
    trace_reason = None
    primary_error_clause = None
    v49_analysis = None

    if format_correct and pred_sql:
        pred_sql = re.sub(r'\s+', ' ', pred_sql)
        print(f"[DB NAME]: {db_name}")
        print(f"[Gold SQL]: {gold_sql}")
        print(f"[Pred SQL]: {pred_sql}")

        # Execute pred SQL first
        import sqlite3
        error_msg = None
        try:
            conn = sqlite3.connect(db_path, timeout=10)
            conn.text_factory = str
            cursor = conn.cursor()
            cursor.execute(pred_sql)
            pred_result = cursor.fetchall()
            pred_col_names = [desc[0] for desc in cursor.description] if cursor.description else []
            conn.close()
            pred_exec_success = True
        except Exception as e:
            pred_exec_success = False
            error_msg = str(e)
            pred_result = None
            pred_col_names = None

        if not pred_exec_success:
            exec_status = 'Unexecutable'
        else:
            try:
                exec_status = func_timeout(
                    timeout=30,
                    func=eval_exec_match,
                    args=(db_path, pred_sql, gold_sql),
                    kwargs={
                        'plug_value': False,
                        'keep_distinct': False,
                        'progress_bar_for_each_datapoint': False,
                    }
                )
            except FunctionTimedOut:
                exec_status = 'Unexecutable'
                error_msg = 'Query execution timed out'
            except Exception as e:
                exec_status = 'Unexecutable'
                error_msg = str(e)

        print(f"[Exec status]: {exec_status}")
        if error_msg:
            print(f"[Error msg]: {error_msg}")

        # Get clause token positions
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
        TIMEOUT_SECONDS = 60

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    map_response_clauses_to_tokens,
                    processed_str, pred_sql, tokenizer, response_start
                )
                clause_token_positions = future.result(timeout=TIMEOUT_SECONDS)
                print(f"[Clause Positions]: {clause_token_positions}")
        except FuturesTimeoutError:
            print(f"[Warning] Clause mapping timed out after {TIMEOUT_SECONDS}s")
            clause_token_positions = None
        except Exception as e:
            print(f"[Warning] Clause mapping failed: {e}")
            clause_token_positions = None

        # Get reasoning grounding (if available)
        try:
            from .reasoning_grounder import compute_reasoning_grounding
            if think_text and clause_token_positions:
                reasoning_token_positions = compute_reasoning_grounding(
                    think_text, pred_sql, clause_token_positions, tokenizer, response_start
                )
                print(f"[Reasoning Grounding]: {len(reasoning_token_positions) if reasoning_token_positions else 0} sentences")
        except Exception as e:
            print(f"[Warning] Reasoning grounding failed: {e}")
            reasoning_token_positions = None

        # Assign credit based on execution result
        if exec_status == 'Unexecutable':
            if error_msg:
                error_analysis = analyze_execution_error_v45(error_msg, pred_sql, db_path)
                error_clauses = error_analysis.get('penalty_clauses', [])
                primary_error_clause = error_analysis.get('primary_clause')
                trace_reason = error_analysis.get('trace_reason')
                print(f"[EXPO-SQL Error Analysis (Backward Tracing)]")
                print(f"  Error Type: {error_analysis.get('error_type')}")
                print(f"  Primary Clause: {primary_error_clause}")
                print(f"  Penalty Clauses: {error_clauses}")
            else:
                error_clauses = []
                primary_error_clause = None
                trace_reason = None

            if error_clauses and clause_token_positions:
                total_clauses = len(clause_token_positions)
                error_count = len(error_clauses)
                normal_count = total_clauses - error_count
                exec_score = (error_count * V45_SCORE_EXEC_ERROR_CAUSE + normal_count * V45_SCORE_EXEC_ERROR_NORMAL) / total_clauses
            else:
                exec_score = V45_SCORE_EXEC_ERROR_CAUSE

        elif exec_status == 'Mismatch':
            exec_score = 0.0

            try:
                conn = sqlite3.connect(db_path, timeout=10)
                conn.text_factory = str
                cursor = conn.cursor()
                cursor.execute(gold_sql)
                gold_result = cursor.fetchall()
                gold_col_names = [desc[0] for desc in cursor.description] if cursor.description else []
                conn.close()

                print(f"[EXPO-SQL Mismatch Analysis (Combined: Rule + Incremental)]")
                print(f"  Gold Result: {gold_result[:3]}{'...' if len(gold_result) > 3 else ''} ({len(gold_result)} rows)")
                print(f"  Pred Result: {pred_result[:3]}{'...' if len(pred_result) > 3 else ''} ({len(pred_result)} rows)")

                clause_segments = {}
                if clause_token_positions:
                    for clause, (start, end) in clause_token_positions.items():
                        clause_segments[clause] = (start, end)

                total_segments = seq_len

                # EXPO-SQL: Clause-level analysis (rule + incremental)
                v49_analysis = analyze_mismatch_v49(
                    gold_result=gold_result,
                    pred_result=pred_result,
                    pred_sql=pred_sql,
                    db_path=db_path,
                    clause_segments=clause_segments,
                    total_segments=total_segments,
                    gold_cols=gold_col_names,
                    pred_cols=pred_col_names,
                )

                print(f"  [EXPO-SQL Analysis Results]")
                print(f"    Final Diff Types: {v49_analysis.get('final_diff_types')}")
                print(f"    Causal Clauses: {v49_analysis.get('causal_clauses')}")
                analysis_details = v49_analysis.get('analysis_details', {})
                print(f"    Certain Diffs: {analysis_details.get('certain_diffs', [])}")
                print(f"    Uncertain Diffs: {analysis_details.get('uncertain_diffs', [])}")
                print(f"    From Rule-based: {analysis_details.get('from_rule_based', [])}")
                print(f"    From Ablation: {analysis_details.get('from_ablation', [])}")

                causal_clauses = v49_analysis.get('causal_clauses', [])

                clause_responsibilities = {}
                if clause_token_positions:
                    for clause in clause_token_positions.keys():
                        if clause in causal_clauses:
                            clause_responsibilities[clause] = 1.0
                        else:
                            clause_responsibilities[clause] = 0.0

                print(f"    Final Clause Responsibilities: {clause_responsibilities}")

            except Exception as e:
                import traceback
                causal_clauses = None
                clause_responsibilities = None
                v49_analysis = {'error': str(e)}
                print(f"  -> V4-9 analysis failed: {e}")
                traceback.print_exc()

            if clause_responsibilities and clause_token_positions:
                total_clauses = len(clause_token_positions)
                clause_rewards = {
                    c: compute_v45_mismatch_reward(clause_responsibilities.get(c, 0.0))
                    for c in clause_token_positions.keys()
                }
                total_reward = sum(clause_rewards.values())
                result_score = total_reward / total_clauses
                print(f"    Clause Rewards: {clause_rewards}")
            else:
                result_score = 0.0
                clause_rewards = None
                print(f"    [Fallback] Analysis failed, uniform reward=0.0")

        elif exec_status == 'Match':
            exec_score = 0.0
            result_score = V45_SCORE_MATCH

    total_score = format_score + exec_score + result_score

    print("\n" + "-"*80)
    print(f" Final Score [EXPO-SQL: Clause-level] ".center(80, '-'))
    print(f" -- Format Score: {format_score}")
    print(f" -- Exec Score: {exec_score:.3f}")
    print(f" -- Result Score: {result_score:.3f}")
    print(f" -- Total Score: {total_score:.3f}")
    if exec_status == 'Mismatch':
        print(f" -- Causal Clauses: {causal_clauses}")
        if v49_analysis:
            print(f" -- Final Diff Types: {v49_analysis.get('final_diff_types')}")
            analysis_details = v49_analysis.get('analysis_details', {})
            print(f" -- From Rule-based: {analysis_details.get('from_rule_based', [])}")
            print(f" -- From Ablation: {analysis_details.get('from_ablation', [])}")
    print("="*80 + "\n")

    token_rewards = build_v45_rewards(
        format_correct=format_correct,
        exec_status=exec_status if exec_status else 'Unexecutable',
        error_clauses=error_clauses,
        causal_clauses=causal_clauses,
        clause_responsibilities=clause_responsibilities,
        clause_token_positions=clause_token_positions,
        reasoning_token_positions=reasoning_token_positions,
        seq_len=seq_len,
        response_start=response_start,
        response_end=None,
        has_reasoning=has_reasoning,
    )

    details = {
        'format_correct': format_correct,
        'exec_status': exec_status,
        'error_clauses': error_clauses,
        'primary_error_clause': primary_error_clause,
        'trace_reason': trace_reason,
        'error_msg': error_msg,
        'causal_clauses': causal_clauses,
        'clause_responsibilities': clause_responsibilities,
        'v49_analysis': v49_analysis,
        'has_reasoning': has_reasoning,
        'clause_token_positions': clause_token_positions,
        'reasoning_token_positions': reasoning_token_positions,
        'pred_sql': pred_sql,
        'gold_sql': gold_sql,
        'processed_str': processed_str,
        'scores': {
            'format': format_score,
            'exec': exec_score,
            'result': result_score,
            'total': total_score,
        }
    }

    return total_score, token_rewards, details

