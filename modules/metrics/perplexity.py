"""Perplexity metric implementation."""

import math
from typing import List, Dict, Tuple
from ..utils.text_processing import tokenize


def calculate_perplexity_from_probs(token_probs: List[float]) -> Dict:
    """Calculate perplexity from token probabilities.
    
    Perplexity = exp(-1/N * Σ log(P(token_i)))
    
    Args:
        token_probs: List of probabilities for each token (0 to 1)
        
    Returns:
        Dictionary with perplexity and components
    """
    if not token_probs or any(p <= 0 for p in token_probs):
        return {
            "perplexity": float('inf'),
            "avg_log_prob": float('-inf'),
            "num_tokens": len(token_probs),
            "token_details": []
        }
    
    # Calculate log probabilities
    log_probs = [math.log(p) for p in token_probs]
    avg_log_prob = sum(log_probs) / len(log_probs)
    
    # Calculate perplexity
    perplexity = math.exp(-avg_log_prob)
    
    # Token-level details
    token_details = [
        {
            "token_index": i,
            "probability": p,
            "log_probability": lp,
            "perplexity_contrib": math.exp(-lp)
        }
        for i, (p, lp) in enumerate(zip(token_probs, log_probs))
    ]
    
    return {
        "perplexity": perplexity,
        "avg_log_prob": avg_log_prob,
        "num_tokens": len(token_probs),
        "token_details": token_details,
        "cross_entropy": -avg_log_prob
    }


def simulate_token_probabilities(text: str, 
                                  base_confidence: float = 0.7,
                                  variation: float = 0.2) -> List[float]:
    """Simulate token probabilities for demonstration.
    
    In real scenarios, these come from the language model's softmax output.
    This is a simulation for educational purposes.
    
    Args:
        text: Input text
        base_confidence: Average probability (0-1)
        variation: How much probabilities vary
        
    Returns:
        List of simulated token probabilities
    """
    tokens = tokenize(text)
    import random
    
    # Set seed for reproducibility
    random.seed(sum(ord(c) for c in text))
    
    probs = []
    for i, token in enumerate(tokens):
        # Vary probability based on token characteristics
        # Common words have higher probability
        is_common = len(token) <= 4 and token.isalpha()
        
        if is_common:
            base = base_confidence + 0.1
        else:
            base = base_confidence - 0.1
        
        # Add some randomness
        prob = base + random.uniform(-variation, variation)
        prob = max(0.01, min(0.99, prob))  # Clamp between 0.01 and 0.99
        
        probs.append(prob)
    
    return probs


def calculate_perplexity_approximation(text: str, 
                                        model_confidence: str = "medium") -> Dict:
    """Calculate approximate perplexity for demonstration.
    
    Args:
        text: Input text
        model_confidence: "high", "medium", or "low"
        
    Returns:
        Dictionary with perplexity and token breakdown
    """
    tokens = tokenize(text)
    
    # Map confidence to base probability
    confidence_map = {
        "high": 0.85,
        "medium": 0.65,
        "low": 0.40
    }
    
    base_confidence = confidence_map.get(model_confidence, 0.65)
    
    # Generate simulated probabilities
    token_probs = simulate_token_probabilities(text, base_confidence, 0.15)
    
    # Calculate perplexity
    result = calculate_perplexity_from_probs(token_probs)
    
    # Add token text for display
    for i, token in enumerate(tokens):
        if i < len(result["token_details"]):
            result["token_details"][i]["token"] = token
    
    return result


def interpret_perplexity(perplexity: float) -> str:
    """Interpret perplexity score.
    
    Lower is better. Perplexity = number of choices the model had at each step.
    
    Args:
        perplexity: Perplexity score (>= 1)
        
    Returns:
        Interpretation string
    """
    if perplexity < 10:
        return "Excellent (Model is very confident, almost deterministic)"
    elif perplexity < 50:
        return "Good (Model is confident with minor uncertainty)"
    elif perplexity < 100:
        return "Fair (Model has moderate uncertainty)"
    elif perplexity < 500:
        return "Poor (Model is often confused)"
    else:
        return "Very Poor (Model is very confused, near random)"


def get_perplexity_grade(perplexity: float) -> str:
    """Get letter grade for perplexity.
    
    Args:
        perplexity: Perplexity score
        
    Returns:
        Letter grade (A-F)
    """
    if perplexity < 20:
        return "A"
    elif perplexity < 50:
        return "B"
    elif perplexity < 100:
        return "C"
    elif perplexity < 200:
        return "D"
    else:
        return "F"


def calculate_perplexity_with_external_model(text: str, 
                                               api_provider: str = "openai") -> Dict:
    """Placeholder for real API-based perplexity calculation.
    
    Note: Most LLM APIs don't expose raw token probabilities.
    This would require using a local model or special API endpoints.
    
    Args:
        text: Input text
        api_provider: API provider name
        
    Returns:
        Dictionary with perplexity (placeholder)
    """
    # Placeholder - real implementation would call API or local model
    return {
        "perplexity": None,
        "note": f"Real perplexity calculation requires local model or {api_provider} logprobs API",
        "simulation_available": True
    }
