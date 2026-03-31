"""Mean Reciprocal Rank (MRR) metric implementation."""

from typing import List, Dict, Tuple, Union
import statistics


def calculate_reciprocal_rank(ranked_list: List[str], 
                               correct_answer: str,
                               case_sensitive: bool = False) -> Dict:
    """Calculate Reciprocal Rank for a single query.
    
    RR = 1 / rank_of_correct_answer
    If not found, RR = 0
    
    Args:
        ranked_list: List of ranked answers (best first)
        correct_answer: The correct answer to find
        case_sensitive: Whether matching is case-sensitive
        
    Returns:
        Dictionary with RR and rank information
    """
    if not case_sensitive:
        ranked_list_lower = [item.lower() for item in ranked_list]
        correct_answer_lower = correct_answer.lower()
        search_list = ranked_list_lower
        search_answer = correct_answer_lower
    else:
        search_list = ranked_list
        search_answer = correct_answer
    
    # Find rank of correct answer
    rank = None
    for i, item in enumerate(search_list, 1):
        if item == search_answer:
            rank = i
            break
    
    if rank is None:
        return {
            "reciprocal_rank": 0.0,
            "rank": None,
            "found": False,
            "correct_answer": correct_answer,
            "total_candidates": len(ranked_list)
        }
    
    return {
        "reciprocal_rank": 1.0 / rank,
        "rank": rank,
        "found": True,
        "correct_answer": correct_answer,
        "total_candidates": len(ranked_list),
        "top_k": rank <= 3  # Considered good if in top 3
    }


def calculate_mrr(query_results: List[Dict]) -> Dict:
    """Calculate Mean Reciprocal Rank across multiple queries.
    
    MRR = (1/|Q|) * Σ (1/rank_i)
    
    Args:
        query_results: List of dictionaries containing:
            - "question": The question text
            - "ranked_answers": List of ranked answers
            - "correct_answer": The correct answer
            
    Returns:
        Dictionary with MRR and breakdown
    """
    rr_scores = []
    query_details = []
    
    for result in query_results:
        question = result.get("question", "")
        ranked_answers = result.get("ranked_answers", [])
        correct_answer = result.get("correct_answer", "")
        
        rr_result = calculate_reciprocal_rank(ranked_answers, correct_answer)
        
        rr_scores.append(rr_result["reciprocal_rank"])
        query_details.append({
            "question": question,
            "correct_answer": correct_answer,
            "rank": rr_result["rank"],
            "reciprocal_rank": rr_result["reciprocal_rank"],
            "found": rr_result["found"],
            "ranked_answers": ranked_answers[:5]  # Store top 5 for display
        })
    
    # Calculate MRR
    mrr = statistics.mean(rr_scores) if rr_scores else 0.0
    
    # Additional statistics
    found_count = sum(1 for q in query_details if q["found"])
    top1_count = sum(1 for q in query_details if q["rank"] == 1)
    top3_count = sum(1 for q in query_details if q["rank"] and q["rank"] <= 3)
    
    return {
        "mrr": mrr,
        "num_queries": len(query_results),
        "reciprocal_ranks": rr_scores,
        "query_details": query_details,
        "found_rate": found_count / len(query_results) if query_results else 0,
        "top1_accuracy": top1_count / len(query_results) if query_results else 0,
        "top3_accuracy": top3_count / len(query_results) if query_results else 0,
        "hits_at_1": top1_count,
        "hits_at_3": top3_count
    }


def calculate_mrr_simple(ranked_lists: List[List[str]], 
                          correct_answers: List[str]) -> Dict:
    """Simplified MRR calculation from parallel lists.
    
    Args:
        ranked_lists: List of ranked answer lists
        correct_answers: List of correct answers (parallel to ranked_lists)
        
    Returns:
        Dictionary with MRR results
    """
    query_results = [
        {
            "question": f"Query {i+1}",
            "ranked_answers": ranked,
            "correct_answer": correct
        }
        for i, (ranked, correct) in enumerate(zip(ranked_lists, correct_answers))
    ]
    
    return calculate_mrr(query_results)


def interpret_mrr(mrr: float) -> str:
    """Interpret MRR score quality.
    
    MRR ranges from 0 to 1 (perfect ranking).
    
    Args:
        mrr: Mean Reciprocal Rank (0-1)
        
    Returns:
        Quality description
    """
    if mrr >= 0.8:
        return "Excellent (Usually ranks correct answer at #1)"
    elif mrr >= 0.6:
        return "Good (Usually in top 2)"
    elif mrr >= 0.4:
        return "Fair (Usually in top 3)"
    elif mrr >= 0.2:
        return "Poor (Correct answer often buried)"
    else:
        return "Very Poor (Rarely finds correct answer)"


def get_mrr_grade(mrr: float) -> str:
    """Get letter grade for MRR.
    
    Args:
        mrr: Mean Reciprocal Rank
        
    Returns:
        Letter grade (A-F)
    """
    if mrr >= 0.9:
        return "A+"
    elif mrr >= 0.8:
        return "A"
    elif mrr >= 0.7:
        return "B+"
    elif mrr >= 0.6:
        return "B"
    elif mrr >= 0.5:
        return "C+"
    elif mrr >= 0.4:
        return "C"
    elif mrr >= 0.3:
        return "D"
    else:
        return "F"


def visualize_ranking(ranked_list: List[str], 
                     correct_answer: str,
                     max_display: int = 5) -> List[Dict]:
    """Create visualization data for a ranking.
    
    Args:
        ranked_list: List of ranked answers
        correct_answer: The correct answer
        max_display: Maximum items to display
        
    Returns:
        List of dictionaries with rank info for display
    """
    result = []
    found_rank = None
    
    for i, answer in enumerate(ranked_list[:max_display], 1):
        is_correct = answer.lower() == correct_answer.lower()
        if is_correct:
            found_rank = i
        
        result.append({
            "rank": i,
            "answer": answer,
            "is_correct": is_correct,
            "reciprocal_score": 1.0 / i if is_correct else 0.0
        })
    
    return result
