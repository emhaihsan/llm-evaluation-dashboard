"""BERT Score metric implementation using sentence embeddings."""

from typing import List, Dict, Tuple
import numpy as np
from ..utils.text_processing import tokenize

# Try to import sentence-transformers, fall back to simple implementation
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors.
    
    Args:
        vec1: First vector
        vec2: Second vector
        
    Returns:
        Cosine similarity (-1 to 1)
    """
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def simple_embedding(text: str, embedding_dim: int = 384) -> np.ndarray:
    """Create a simple deterministic embedding for demonstration.
    
    In production, use sentence-transformers or bert-score library.
    This is a simulation that creates consistent embeddings based on text content.
    
    Args:
        text: Input text
        embedding_dim: Dimension of embedding vector
        
    Returns:
        Embedding vector
    """
    # Simple hash-based embedding for demonstration
    tokens = tokenize(text)
    
    # Initialize embedding
    embedding = np.zeros(embedding_dim)
    
    # Create embedding based on token hashes
    for i, token in enumerate(tokens):
        # Use hash to create deterministic but distributed values
        token_hash = hash(token) % (2**32)
        np.random.seed(token_hash)
        
        # Add weighted contribution
        token_embedding = np.random.randn(embedding_dim)
        # Weight by position (earlier tokens slightly more important)
        weight = 1.0 / (1 + i * 0.1)
        embedding += token_embedding * weight
    
    # Normalize
    if len(tokens) > 0:
        embedding /= len(tokens)
    
    # Add some sentence-level statistics
    np.random.seed(hash(text) % (2**32))
    embedding += np.random.randn(embedding_dim) * 0.1
    
    return embedding


def calculate_bert_score_simple(reference: str, 
                                 candidate: str,
                                 model_name: str = "demo") -> Dict:
    """Calculate BERT-like score using simple embeddings.
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        model_name: Model identifier (for demo purposes)
        
    Returns:
        Dictionary with precision, recall, F1
    """
    # Get embeddings
    ref_embedding = simple_embedding(reference)
    cand_embedding = simple_embedding(candidate)
    
    # Calculate cosine similarity
    similarity = cosine_similarity(ref_embedding, cand_embedding)
    
    # Normalize to 0-1 range (cosine similarity is -1 to 1)
    similarity = (similarity + 1) / 2
    
    # For sentence-level similarity, precision = recall = F1
    # BERT Score at token level would have different P/R
    return {
        "precision": similarity,
        "recall": similarity,
        "f1": similarity,
        "similarity": similarity,
        "cosine_similarity": similarity * 2 - 1,  # Back to -1 to 1
        "model": model_name,
        "embedding_dim": len(ref_embedding),
        "reference_tokens": len(tokenize(reference)),
        "candidate_tokens": len(tokenize(candidate))
    }


def calculate_token_level_similarity(reference: str, 
                                      candidate: str) -> Dict:
    """Simulate token-level BERT Score with alignment visualization.
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        
    Returns:
        Dictionary with token-level alignment
    """
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    
    # Create token embeddings
    ref_embeddings = [simple_embedding(token, 128) for token in ref_tokens]
    cand_embeddings = [simple_embedding(token, 128) for token in cand_tokens]
    
    # Calculate similarity matrix
    similarity_matrix = np.zeros((len(ref_tokens), len(cand_tokens)))
    
    for i, ref_emb in enumerate(ref_embeddings):
        for j, cand_emb in enumerate(cand_embeddings):
            sim = cosine_similarity(ref_emb, cand_emb)
            # Normalize to 0-1
            similarity_matrix[i, j] = (sim + 1) / 2
    
    # Greedy matching for visualization
    matches = []
    used_cand = set()
    
    for i in range(len(ref_tokens)):
        best_match = -1
        best_score = -1
        
        for j in range(len(cand_tokens)):
            if j not in used_cand and similarity_matrix[i, j] > best_score:
                best_score = similarity_matrix[i, j]
                best_match = j
        
        if best_match >= 0 and best_score > 0.3:  # Threshold
            matches.append({
                "ref_token": ref_tokens[i],
                "ref_pos": i,
                "cand_token": cand_tokens[best_match],
                "cand_pos": best_match,
                "similarity": best_score
            })
            used_cand.add(best_match)
    
    # Calculate metrics from matches
    if matches:
        avg_similarity = sum(m["similarity"] for m in matches) / len(matches)
        precision = len(matches) / len(cand_tokens) if cand_tokens else 0
        recall = len(matches) / len(ref_tokens) if ref_tokens else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    else:
        avg_similarity = 0
        precision = recall = f1 = 0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_similarity": avg_similarity,
        "similarity_matrix": similarity_matrix.tolist(),
        "matches": matches,
        "ref_tokens": ref_tokens,
        "cand_tokens": cand_tokens,
        "num_matches": len(matches)
    }


def calculate_bert_score(reference: str, 
                         candidate: str,
                         use_real_model: bool = False) -> Dict:
    """Calculate BERT Score with fallback to simple implementation.
    
    Args:
        reference: Ground truth text
        candidate: Model prediction text
        use_real_model: Whether to try loading real sentence-transformers model
        
    Returns:
        Dictionary with BERT Score results
    """
    if use_real_model and SENTENCE_TRANSFORMERS_AVAILABLE:
        try:
            # Try to use real model
            model = SentenceTransformer('all-MiniLM-L6-v2')
            ref_emb = model.encode(reference)
            cand_emb = model.encode(candidate)
            
            similarity = cosine_similarity(ref_emb, cand_emb)
            similarity = (similarity + 1) / 2
            
            return {
                "precision": similarity,
                "recall": similarity,
                "f1": similarity,
                "similarity": similarity,
                "model": "sentence-transformers/all-MiniLM-L6-v2",
                "is_real_model": True
            }
        except Exception as e:
            # Fall back to simple implementation
            pass
    
    # Use simple implementation
    result = calculate_bert_score_simple(reference, candidate)
    result["is_real_model"] = False
    result["note"] = "Using simulation. Install sentence-transformers for real embeddings."
    
    return result


def interpret_bert_score(f1: float) -> str:
    """Interpret BERT Score F1 quality.
    
    Args:
        f1: BERT Score F1 (0-1)
        
    Returns:
        Quality description
    """
    if f1 >= 0.9:
        return "Excellent (Semantically identical)"
    elif f1 >= 0.7:
        return "Good (Very similar meaning)"
    elif f1 >= 0.5:
        return "Fair (Related meaning)"
    elif f1 >= 0.3:
        return "Poor (Some semantic overlap)"
    else:
        return "Very Poor (Little semantic relation)"


def get_bert_score_grade(f1: float) -> str:
    """Get letter grade for BERT Score.
    
    Args:
        f1: BERT Score F1
        
    Returns:
        Letter grade (A-F)
    """
    if f1 >= 0.85:
        return "A"
    elif f1 >= 0.75:
        return "B"
    elif f1 >= 0.60:
        return "C"
    elif f1 >= 0.40:
        return "D"
    else:
        return "F"
