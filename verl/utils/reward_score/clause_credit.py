"""
Clause-level Credit Calculator

Computes F1 score for each SQL clause comparing prediction to gold.
"""

from typing import Dict, List, Set, Tuple, Optional

try:
    from .clause_extractor import extract_clauses, CLAUSE_TYPES, normalize_element
except ImportError:
    from clause_extractor import extract_clauses, CLAUSE_TYPES, normalize_element


def compute_f1(pred_elements: List[str], gold_elements: List[str]) -> Tuple[float, Dict]:
    """
    Compute F1 score between predicted and gold elements.

    Args:
        pred_elements: List of predicted elements
        gold_elements: List of gold elements

    Returns:
        f1_score: Float in range [0, 1]
        details: Dict with TP, FP, FN, precision, recall
    """
    pred_set = set(pred_elements) if pred_elements else set()
    gold_set = set(gold_elements) if gold_elements else set()

    # Handle empty cases
    if not pred_set and not gold_set:
        return 1.0, {'tp': 0, 'fp': 0, 'fn': 0, 'precision': 1.0, 'recall': 1.0, 'matched': [], 'missing': [], 'extra': []}

    if not gold_set:
        # Gold has nothing but pred has something - all false positives
        return 0.0, {'tp': 0, 'fp': len(pred_set), 'fn': 0, 'precision': 0.0, 'recall': 1.0, 'matched': [], 'missing': [], 'extra': list(pred_set)}

    if not pred_set:
        # Gold has something but pred has nothing - all false negatives
        return 0.0, {'tp': 0, 'fp': 0, 'fn': len(gold_set), 'precision': 1.0, 'recall': 0.0, 'matched': [], 'missing': list(gold_set), 'extra': []}

    # Compute TP, FP, FN
    tp_set = pred_set & gold_set
    fp_set = pred_set - gold_set
    fn_set = gold_set - pred_set

    tp = len(tp_set)
    fp = len(fp_set)
    fn = len(fn_set)

    # Compute precision and recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # Compute F1
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    details = {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': precision,
        'recall': recall,
        'matched': list(tp_set),
        'missing': list(fn_set),  # In gold but not in pred
        'extra': list(fp_set),    # In pred but not in gold
    }

    return f1, details


def compute_fuzzy_f1(pred_elements: List[str], gold_elements: List[str], threshold: float = 0.8) -> Tuple[float, Dict]:
    """
    Compute F1 score with fuzzy matching for partial credit.

    Elements that are similar (substring match, etc.) get partial credit.

    Args:
        pred_elements: List of predicted elements
        gold_elements: List of gold elements
        threshold: Similarity threshold for fuzzy match

    Returns:
        f1_score: Float in range [0, 1]
        details: Dict with matching details
    """
    pred_list = list(pred_elements) if pred_elements else []
    gold_list = list(gold_elements) if gold_elements else []

    if not pred_list and not gold_list:
        return 1.0, {'tp': 0, 'fp': 0, 'fn': 0, 'precision': 1.0, 'recall': 1.0}

    if not gold_list:
        return 0.0, {'tp': 0, 'fp': len(pred_list), 'fn': 0, 'precision': 0.0, 'recall': 1.0}

    if not pred_list:
        return 0.0, {'tp': 0, 'fp': 0, 'fn': len(gold_list), 'precision': 1.0, 'recall': 0.0}

    def similarity(a: str, b: str) -> float:
        """Simple similarity based on common tokens."""
        a_tokens = set(a.split())
        b_tokens = set(b.split())

        if not a_tokens or not b_tokens:
            return 1.0 if a == b else 0.0

        intersection = len(a_tokens & b_tokens)
        union = len(a_tokens | b_tokens)

        return intersection / union if union > 0 else 0.0

    # Greedy matching
    matched_pred = set()
    matched_gold = set()
    partial_matches = []

    # First pass: exact matches
    for i, pred in enumerate(pred_list):
        for j, gold in enumerate(gold_list):
            if j in matched_gold:
                continue
            if pred == gold:
                matched_pred.add(i)
                matched_gold.add(j)
                partial_matches.append((pred, gold, 1.0))
                break

    # Second pass: fuzzy matches
    for i, pred in enumerate(pred_list):
        if i in matched_pred:
            continue
        best_match = None
        best_score = 0.0
        best_j = -1

        for j, gold in enumerate(gold_list):
            if j in matched_gold:
                continue
            score = similarity(pred, gold)
            if score >= threshold and score > best_score:
                best_score = score
                best_match = gold
                best_j = j

        if best_match is not None:
            matched_pred.add(i)
            matched_gold.add(best_j)
            partial_matches.append((pred, best_match, best_score))

    # Compute scores
    tp = sum(score for _, _, score in partial_matches)
    fp = len(pred_list) - len(matched_pred)
    fn = len(gold_list) - len(matched_gold)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    details = {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': precision,
        'recall': recall,
        'partial_matches': partial_matches,
    }

    return f1, details


def compute_clause_credits(pred_sql: str, gold_sql: str, use_fuzzy: bool = False) -> Dict[str, float]:
    """
    Compute F1 credit for each clause type.

    Args:
        pred_sql: Predicted SQL query
        gold_sql: Gold SQL query
        use_fuzzy: Whether to use fuzzy matching

    Returns:
        Dictionary mapping clause type to F1 score
    """
    pred_clauses = extract_clauses(pred_sql)
    gold_clauses = extract_clauses(gold_sql)

    credits = {}
    details = {}

    compute_fn = compute_fuzzy_f1 if use_fuzzy else compute_f1

    for clause_type in CLAUSE_TYPES:
        if clause_type == 'NONE':
            continue

        pred_elements = pred_clauses.get(clause_type, [])
        gold_elements = gold_clauses.get(clause_type, [])

        f1, clause_details = compute_fn(pred_elements, gold_elements)
        credits[clause_type] = f1
        details[clause_type] = clause_details

    return credits, details


def compute_weighted_credit(credits: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
    """
    Compute weighted average of clause credits.

    Args:
        credits: Dictionary of clause type to F1 score
        weights: Optional custom weights for each clause

    Returns:
        Weighted average credit score
    """
    if weights is None:
        # Default weights based on clause importance
        weights = {
            'SELECT': 2.0,
            'FROM': 1.5,
            'JOIN': 1.5,
            'WHERE': 2.0,
            'GROUP_BY': 1.0,
            'HAVING': 1.0,
            'ORDER_BY': 0.5,
            'LIMIT': 0.5,
            'CTE': 1.0,
            'SUBQUERY': 1.5,
            'UNION': 1.0,
        }

    total_weight = 0
    total_score = 0

    for clause_type, f1 in credits.items():
        if clause_type in weights:
            w = weights[clause_type]
            total_weight += w
            total_score += w * f1

    if total_weight == 0:
        return 0.0

    return total_score / total_weight


def credit_to_reward(credit: float, min_reward: float = -3.0, max_reward: float = 1.0) -> float:
    """
    Map credit score [0, 1] to reward range [min_reward, max_reward].

    Args:
        credit: Credit score in [0, 1]
        min_reward: Minimum reward (for credit=0)
        max_reward: Maximum reward (for credit=1)

    Returns:
        Reward value
    """
    # Linear mapping: credit=0 -> min_reward, credit=1 -> max_reward
    return credit * (max_reward - min_reward) + min_reward


# ============================================================================
# Test Function
# ============================================================================

def test_clause_credit():
    """Test the clause credit calculator."""

    test_cases = [
        # Exact match
        (
            "SELECT name, age FROM users WHERE age > 20",
            "SELECT name, age FROM users WHERE age > 20",
            "Exact match"
        ),
        # Partial match - different columns
        (
            "SELECT name, age FROM users WHERE age > 20",
            "SELECT name, email FROM users WHERE age > 20",
            "Different SELECT column"
        ),
        # Different WHERE
        (
            "SELECT name FROM users WHERE age > 20",
            "SELECT name FROM users WHERE age > 30",
            "Different WHERE condition"
        ),
        # Missing clause
        (
            "SELECT name FROM users",
            "SELECT name FROM users WHERE age > 20",
            "Missing WHERE clause"
        ),
        # Extra clause
        (
            "SELECT name FROM users WHERE age > 20 ORDER BY name",
            "SELECT name FROM users WHERE age > 20",
            "Extra ORDER BY clause"
        ),
        # Complex query
        (
            "SELECT u.name, COUNT(o.id) FROM users u LEFT JOIN orders o ON u.id = o.user_id WHERE u.age > 18 GROUP BY u.name",
            "SELECT u.name, COUNT(o.id) FROM users u LEFT JOIN orders o ON u.id = o.user_id WHERE u.age > 20 GROUP BY u.name HAVING COUNT(o.id) > 0",
            "Complex query difference"
        ),
    ]

    print("=" * 80)
    print(" Clause Credit Calculator Test ")
    print("=" * 80)

    for pred_sql, gold_sql, description in test_cases:
        print(f"\n[Test: {description}]")
        print(f"Pred: {pred_sql[:60]}...")
        print(f"Gold: {gold_sql[:60]}...")

        credits, details = compute_clause_credits(pred_sql, gold_sql)

        print("\nClause Credits (F1):")
        for clause_type, f1 in credits.items():
            if f1 < 1.0 or details[clause_type]['tp'] > 0:
                detail = details[clause_type]
                print(f"  {clause_type}: {f1:.3f} (TP={detail['tp']}, FP={detail['fp']}, FN={detail['fn']})")
                if detail.get('missing'):
                    print(f"    Missing: {detail['missing']}")
                if detail.get('extra'):
                    print(f"    Extra: {detail['extra']}")

        weighted = compute_weighted_credit(credits)
        reward = credit_to_reward(weighted)
        print(f"\nWeighted Credit: {weighted:.3f}")
        print(f"Reward (mapped to [-3, 1]): {reward:.3f}")

        print("-" * 40)

    print("\n[Test Complete]")


if __name__ == "__main__":
    test_clause_credit()
