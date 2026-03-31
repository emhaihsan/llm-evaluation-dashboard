"""BLEU Score implementation with visualization support."""

import math
from typing import List, Tuple, Dict
from collections import Counter
from ..utils.text_processing import tokenize, count_ngrams


def calculate_bleu(reference: str, candidate: str, max_n: int = 4, 
                   weights: List[float] = None) -> Dict:
    """Calculate BLEU score with detailed breakdown.
    
    BLEU = BP * exp(Σ w_n * log(p_n))
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        max_n: Maximum n-gram size (default 4 for BLEU-4)
        weights: Weights for each n-gram precision (default uniform)
        
    Returns:
        Dictionary with BLEU score and component breakdown
    """
    if weights is None:
        weights = [1.0 / max_n] * max_n
    
    # Tokenize
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    
    # Calculate n-gram precisions
    precisions = []
    clipped_counts = []
    total_counts = []
    
    for n in range(1, max_n + 1):
        # Count n-grams
        ref_counts = count_ngrams(ref_tokens, n)
        cand_counts = count_ngrams(cand_tokens, n)
        
        # Calculate clipped counts
        clipped_count = 0
        total_count = 0
        
        for ngram, count in cand_counts.items():
            total_count += count
            clipped_count += min(count, ref_counts.get(ngram, 0))
        
        # Calculate precision
        if total_count == 0:
            precision = 0.0
        else:
            precision = clipped_count / total_count
        
        precisions.append(precision)
        clipped_counts.append(clipped_count)
        total_counts.append(total_count)
    
    # Calculate brevity penalty
    ref_len = len(ref_tokens)
    cand_len = len(cand_tokens)
    
    if cand_len > ref_len:
        bp = 1.0
    elif cand_len == 0:
        bp = 0.0
    else:
        bp = math.exp(1 - ref_len / cand_len)
    
    # Calculate weighted log precision
    log_precisions = [math.log(p) if p > 0 else -999 for p in precisions]
    weighted_log_sum = sum(w * lp for w, lp in zip(weights, log_precisions))
    
    # Final BLEU score
    if all(p == 0 for p in precisions):
        bleu = 0.0
    else:
        bleu = bp * math.exp(weighted_log_sum)
    
    return {
        "bleu": bleu,
        "brevity_penalty": bp,
        "precisions": precisions,
        "clipped_counts": clipped_counts,
        "total_counts": total_counts,
        "ref_length": ref_len,
        "cand_length": cand_len,
        "weights": weights,
        "geo_mean_precision": math.exp(weighted_log_sum) if any(p > 0 for p in precisions) else 0
    }


def calculate_modified_precision(reference: str, candidate: str, n: int) -> Tuple[float, int, int]:
    """Calculate modified n-gram precision for BLEU.
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        n: N-gram size
        
    Returns:
        (precision, clipped_count, total_count)
    """
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    
    ref_counts = count_ngrams(ref_tokens, n)
    cand_counts = count_ngrams(cand_tokens, n)
    
    clipped_count = 0
    total_count = 0
    
    for ngram, count in cand_counts.items():
        total_count += count
        clipped_count += min(count, ref_counts.get(ngram, 0))
    
    if total_count == 0:
        return 0.0, 0, 0
    
    return clipped_count / total_count, clipped_count, total_count


def get_matching_ngrams_detailed(reference: str, candidate: str, n: int) -> Dict:
    """Get detailed matching information for visualization.
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        n: N-gram size
        
    Returns:
        Dictionary with matching details
    """
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    
    ref_counts = count_ngrams(ref_tokens, n)
    cand_counts = count_ngrams(cand_tokens, n)
    
    matches = []
    over_matches = []
    
    for ngram, cand_count in cand_counts.items():
        ref_count = ref_counts.get(ngram, 0)
        if ref_count > 0:
            matches.append({
                "ngram": ngram,
                "candidate_count": cand_count,
                "reference_count": ref_count,
                "clipped_count": min(cand_count, ref_count)
            })
        
        if cand_count > ref_count:
            over_matches.append({
                "ngram": ngram,
                "candidate_count": cand_count,
                "reference_count": ref_count,
                "excess": cand_count - ref_count
            })
    
    # Non-matching n-grams
    non_matches = []
    for ngram, cand_count in cand_counts.items():
        if ngram not in ref_counts:
            non_matches.append({
                "ngram": ngram,
                "count": cand_count
            })
    
    return {
        "matches": matches,
        "over_matches": over_matches,
        "non_matches": non_matches,
        "ref_ngrams": list(ref_counts.keys()),
        "cand_ngrams": list(cand_counts.keys()),
        "total_ref_ngrams": len(ref_tokens) - n + 1 if len(ref_tokens) >= n else 0,
        "total_cand_ngrams": len(cand_tokens) - n + 1 if len(cand_tokens) >= n else 0
    }


def interpret_bleu_score(bleu: float) -> str:
    """Interpret BLEU score quality.
    
    Args:
        bleu: BLEU score (0-1)
        
    Returns:
        Quality description
    """
    if bleu >= 0.8:
        return "Excellent (Human-level quality)"
    elif bleu >= 0.6:
        return "Good (Understandable, minor errors)"
    elif bleu >= 0.4:
        return "Fair (Understandable but awkward)"
    elif bleu >= 0.2:
        return "Poor (Many errors, hard to understand)"
    else:
        return "Very Poor (Unintelligible)"
