import numpy as np
import math

def calculate_rmse(true_ratings, pred_ratings):
    """
    Calculates Root Mean Squared Error
    """
    return np.sqrt(np.mean((np.array(true_ratings) - np.array(pred_ratings))**2))

def precision_at_k(recommended_list, relevant_list, k):
    """
    Calculates Precision@K
    Precision = (Recommended items that are relevant) / (Total Recommended)
    """
    recommended_k = recommended_list[:k]
    relevant_set = set(relevant_list)
    recommended_set = set(recommended_k)
    
    intersection = recommended_set.intersection(relevant_set)
    return len(intersection) / k

def recall_at_k(recommended_list, relevant_list, k):
    """
    Calculates Recall@K
    Recall = (Recommended items that are relevant) / (Total Relevant)
    """
    recommended_k = recommended_list[:k]
    relevant_set = set(relevant_list)
    recommended_set = set(recommended_k)
    
    intersection = recommended_set.intersection(relevant_set)
    if len(relevant_set) == 0: return 0
    return len(intersection) / len(relevant_set)

def ndcg_at_k(recommended_list, relevant_list, k):
    """
    Calculates NDCG@K (Normalized Discounted Cumulative Gain)
    """
    dcg = 0
    idcg = 0
    
    relevant_set = set(relevant_list)
    
    # Calculate DCG
    for i, item in enumerate(recommended_list[:k]):
        if item in relevant_set:
            dcg += 1 / math.log2(i + 2) # i+2 because i starts at 0
            
    # Calculate IDCG (Ideal DCG) - assuming we recommended all relevant items first
    num_relevant = len(relevant_set)
    for i in range(min(num_relevant, k)):
        idcg += 1 / math.log2(i + 2)
        
    if idcg == 0: return 0
    return dcg / idcg

if __name__ == "__main__":
    # Test
    rec = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    rel = [1, 3, 5, 7, 11] # 4 relevant items in top 10
    
    print(f"Precision@5: {precision_at_k(rec, rel, 5)}") # 1, 3, 5 are in top 5 -> 3/5 = 0.6
    print(f"Recall@5: {recall_at_k(rec, rel, 5)}")    # 3/5 = 0.6
    print(f"NDCG@5: {ndcg_at_k(rec, rel, 5)}")
