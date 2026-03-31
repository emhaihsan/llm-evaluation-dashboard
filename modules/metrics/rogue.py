"""ROGUE Score implementation with 5 variants."""

from typing import List, Tuple, Dict
from collections import Counter
import math
from ..utils.text_processing import tokenize, get_ngrams, get_skip_bigrams


def longest_common_subsequence(X: List[str], Y: List[str]) -> List[str]:
    """Find the Longest Common Subsequence (LCS) between two sequences.
    
    Args:
        X: First sequence
        Y: Second sequence
        
    Returns:
        The LCS as a list of elements
    """
    m, n = len(X), len(Y)
    
    # Build LCS table
    L = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if X[i-1] == Y[j-1]:
                L[i][j] = L[i-1][j-1] + 1
            else:
                L[i][j] = max(L[i-1][j], L[i][j-1])
    
    # Backtrack to find LCS
    lcs = []
    i, j = m, n
    while i > 0 and j > 0:
        if X[i-1] == Y[j-1]:
            lcs.append(X[i-1])
            i -= 1
            j -= 1
        elif L[i-1][j] > L[i][j-1]:
            i -= 1
        else:
            j -= 1
    
    return lcs[::-1]


def weighted_lcs(X: List[str], Y: List[str], weight_func=None) -> Tuple[int, float]:
    """Calculate Weighted Longest Common Subsequence (ROGUE-W).
    
    Args:
        X: First sequence
        Y: Second sequence
        weight_func: Function to calculate weight based on consecutive length
        
    Returns:
        (lcs_length, weighted_lcs_score)
    """
    if weight_func is None:
        weight_func = lambda x: x ** 1.2  # Default: f(k) = k^1.2
    
    lcs = longest_common_subsequence(X, Y)
    
    if not lcs:
        return 0, 0.0
    
    # Find consecutive sequences in LCS
    consecutive_lengths = []
    current_len = 1
    
    for i in range(1, len(lcs)):
        # Check if consecutive in both sequences
        try:
            idx1_x = X.index(lcs[i-1])
            idx2_x = X.index(lcs[i])
            idx1_y = Y.index(lcs[i-1])
            idx2_y = Y.index(lcs[i])
            
            if idx2_x == idx1_x + 1 and idx2_y == idx1_y + 1:
                current_len += 1
            else:
                consecutive_lengths.append(current_len)
                current_len = 1
        except ValueError:
            consecutive_lengths.append(current_len)
            current_len = 1
    
    consecutive_lengths.append(current_len)
    
    # Calculate weighted LCS
    wlcs = sum(weight_func(length) for length in consecutive_lengths)
    
    return len(lcs), wlcs


def calculate_rogue_n(reference: str, candidate: str, n: int = 1) -> Dict:
    """Calculate ROGUE-N (n-gram based).
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        n: N-gram size (1 for unigram, 2 for bigram)
        
    Returns:
        Dictionary with precision, recall, F1
    """
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    
    # Get n-grams
    ref_ngrams = get_ngrams(ref_tokens, n)
    cand_ngrams = get_ngrams(cand_tokens, n)
    
    if not ref_ngrams or not cand_ngrams:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "matches": 0}
    
    ref_counts = Counter(ref_ngrams)
    cand_counts = Counter(cand_ngrams)
    
    # Count matches
    matches = 0
    for ngram in cand_counts:
        matches += min(cand_counts[ngram], ref_counts.get(ngram, 0))
    
    # Calculate metrics
    recall = matches / len(ref_ngrams) if ref_ngrams else 0.0
    precision = matches / len(cand_ngrams) if cand_ngrams else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matches": matches,
        "ref_ngrams": len(ref_ngrams),
        "cand_ngrams": len(cand_ngrams)
    }


def calculate_rogue_l(reference: str, candidate: str) -> Dict:
    """Calculate ROGUE-L (Longest Common Subsequence based).
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        
    Returns:
        Dictionary with precision, recall, F1
    """
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    
    lcs = longest_common_subsequence(ref_tokens, cand_tokens)
    lcs_len = len(lcs)
    
    if lcs_len == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "lcs": []}
    
    recall = lcs_len / len(ref_tokens) if ref_tokens else 0.0
    precision = lcs_len / len(cand_tokens) if cand_tokens else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "lcs": lcs,
        "lcs_length": lcs_len,
        "ref_length": len(ref_tokens),
        "cand_length": len(cand_tokens)
    }


def calculate_rogue_s(reference: str, candidate: str, max_skip: int = 2) -> Dict:
    """Calculate ROGUE-S (Skip-bigram based).
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        max_skip: Maximum number of words to skip
        
    Returns:
        Dictionary with precision, recall, F1
    """
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    
    # Get skip-bigrams
    ref_skip_bigrams = get_skip_bigrams(ref_tokens, max_skip)
    cand_skip_bigrams = get_skip_bigrams(cand_tokens, max_skip)
    
    if not ref_skip_bigrams or not cand_skip_bigrams:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "matches": 0}
    
    ref_counts = Counter(ref_skip_bigrams)
    cand_counts = Counter(cand_skip_bigrams)
    
    # Count matches
    matches = 0
    for bigram in cand_counts:
        matches += min(cand_counts[bigram], ref_counts.get(bigram, 0))
    
    # Calculate metrics
    recall = matches / len(ref_skip_bigrams) if ref_skip_bigrams else 0.0
    precision = matches / len(cand_skip_bigrams) if cand_skip_bigrams else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matches": matches,
        "ref_skip_bigrams": len(ref_skip_bigrams),
        "cand_skip_bigrams": len(cand_skip_bigrams)
    }


def calculate_rogue_su(reference: str, candidate: str, max_skip: int = 2) -> Dict:
    """Calculate ROGUE-SU (Skip-bigram + Unigram combined).
    
    This combines unigrams with skip-bigrams to avoid the weakness of ROGUE-S
    (which gives 0 when word order is completely reversed).
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        max_skip: Maximum number of words to skip
        
    Returns:
        Dictionary with precision, recall, F1
    """
    # Get ROGUE-1 (unigram) and ROGUE-S
    rogue1 = calculate_rogue_n(reference, candidate, 1)
    rogue_s = calculate_rogue_s(reference, candidate, max_skip)
    
    # Combine: add unigram matches to skip-bigram matches
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    
    ref_unigrams = get_ngrams(ref_tokens, 1)
    cand_unigrams = get_ngrams(cand_tokens, 1)
    ref_skip_bigrams = get_skip_bigrams(ref_tokens, max_skip)
    cand_skip_bigrams = get_skip_bigrams(cand_tokens, max_skip)
    
    # Total counts
    total_ref = len(ref_unigrams) + len(ref_skip_bigrams)
    total_cand = len(cand_unigrams) + len(cand_skip_bigrams)
    
    # Combined matches
    combined_matches = rogue1["matches"] + rogue_s["matches"]
    
    # Calculate combined metrics
    recall = combined_matches / total_ref if total_ref > 0 else 0.0
    precision = combined_matches / total_cand if total_cand > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "rogue1": rogue1,
        "rogue_s": rogue_s,
        "combined_matches": combined_matches
    }


def calculate_rogue_w(reference: str, candidate: str, weight_exponent: float = 1.2) -> Dict:
    """Calculate ROGUE-W (Weighted Longest Common Subsequence).
    
    Rewards consecutive matches more heavily than scattered matches.
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        weight_exponent: Exponent for weight function (default 1.2)
        
    Returns:
        Dictionary with precision, recall, F1
    """
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    
    weight_func = lambda x: x ** weight_exponent
    lcs_len, wlcs = weighted_lcs(ref_tokens, cand_tokens, weight_func)
    
    if wlcs == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "wlcs": 0}
    
    # Calculate f^-1 for normalization
    # For f(k) = k^p, f^-1(x) = x^(1/p)
    f_inv = lambda x: x ** (1.0 / weight_exponent)
    
    # ROGUE-W recall and precision
    recall_denom = f_inv(sum(weight_func(len(seq)) for seq in [[t] for t in ref_tokens]))
    precision_denom = f_inv(sum(weight_func(len(seq)) for seq in [[t] for t in cand_tokens]))
    
    recall = f_inv(wlcs) / len(ref_tokens) if ref_tokens else 0.0
    precision = f_inv(wlcs) / len(cand_tokens) if cand_tokens else 0.0
    
    # Alternative calculation as used in paper
    recall_alt = wlcs / sum(weight_func(len(seq)) for seq in [[t] for t in ref_tokens]) if ref_tokens else 0.0
    
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "recall_alt": recall_alt,
        "wlcs": wlcs,
        "lcs_length": lcs_len,
        "ref_length": len(ref_tokens),
        "cand_length": len(cand_tokens)
    }


def calculate_all_rogue(reference: str, candidate: str) -> Dict:
    """Calculate all ROGUE variants.
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        
    Returns:
        Dictionary with all ROGUE scores
    """
    return {
        "rogue1": calculate_rogue_n(reference, candidate, 1),
        "rogue2": calculate_rogue_n(reference, candidate, 2),
        "rogueL": calculate_rogue_l(reference, candidate),
        "rogueS": calculate_rogue_s(reference, candidate),
        "rogueSU": calculate_rogue_su(reference, candidate),
        "rogueW": calculate_rogue_w(reference, candidate)
    }


def interpret_rogue_score(f1: float) -> str:
    """Interpret ROGUE F1 score quality.
    
    Args:
        f1: ROGUE F1 score (0-1)
        
    Returns:
        Quality description
    """
    if f1 >= 0.5:
        return "Good (Captures most key points)"
    elif f1 >= 0.3:
        return "Fair (Captures some key points)"
    elif f1 >= 0.1:
        return "Poor (Misses most key points)"
    else:
        return "Very Poor (Little to no overlap)"
