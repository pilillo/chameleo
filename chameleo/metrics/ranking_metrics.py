"""
Ranking evaluation metrics for relevance prediction.
"""

import torch
import numpy as np
from typing import List, Union


def ndcg_at_k(y_true: torch.Tensor, y_pred: torch.Tensor, k: int = 10) -> float:
    """
    Normalized Discounted Cumulative Gain at K.
    
    Args:
        y_true: Ground truth relevance scores
        y_pred: Predicted relevance scores  
        k: Cut-off rank
        
    Returns:
        NDCG@K score
    """
    # Sort by predicted scores
    _, indices = torch.sort(y_pred, descending=True)
    y_true_sorted = y_true[indices][:k]
    
    # Compute DCG
    gains = 2 ** y_true_sorted - 1
    discounts = torch.log2(torch.arange(2, k + 2, dtype=torch.float))
    dcg = torch.sum(gains / discounts)
    
    # Compute IDCG
    _, ideal_indices = torch.sort(y_true, descending=True)
    y_true_ideal = y_true[ideal_indices][:k]
    ideal_gains = 2 ** y_true_ideal - 1
    idcg = torch.sum(ideal_gains / discounts)
    
    if idcg == 0:
        return 0.0
    
    return (dcg / idcg).item()


def map_at_k(y_true: torch.Tensor, y_pred: torch.Tensor, k: int = 10) -> float:
    """
    Mean Average Precision at K.
    
    Args:
        y_true: Binary ground truth (0 or 1)
        y_pred: Predicted scores
        k: Cut-off rank
        
    Returns:
        MAP@K score
    """
    _, indices = torch.sort(y_pred, descending=True)
    y_true_sorted = y_true[indices][:k]
    
    relevant_items = torch.cumsum(y_true_sorted, dim=0)
    precision_at_i = relevant_items / torch.arange(1, len(y_true_sorted) + 1, dtype=torch.float)
    
    # Only consider positions where the item is relevant
    ap = torch.sum(precision_at_i * y_true_sorted) / torch.sum(y_true_sorted)
    
    if torch.sum(y_true_sorted) == 0:
        return 0.0
    
    return ap.item()


def precision_at_k(y_true: torch.Tensor, y_pred: torch.Tensor, k: int = 10) -> float:
    """
    Precision at K.
    
    Args:
        y_true: Binary ground truth (0 or 1)
        y_pred: Predicted scores
        k: Cut-off rank
        
    Returns:
        Precision@K score
    """
    _, indices = torch.sort(y_pred, descending=True)
    y_true_sorted = y_true[indices][:k]
    
    return torch.sum(y_true_sorted).item() / k


def recall_at_k(y_true: torch.Tensor, y_pred: torch.Tensor, k: int = 10) -> float:
    """
    Recall at K.
    
    Args:
        y_true: Binary ground truth (0 or 1)
        y_pred: Predicted scores
        k: Cut-off rank
        
    Returns:
        Recall@K score
    """
    _, indices = torch.sort(y_pred, descending=True)
    y_true_sorted = y_true[indices][:k]
    
    total_relevant = torch.sum(y_true)
    if total_relevant == 0:
        return 0.0
    
    return torch.sum(y_true_sorted).item() / total_relevant.item()


def hit_rate_at_k(y_true: torch.Tensor, y_pred: torch.Tensor, k: int = 10) -> float:
    """
    Hit Rate at K (whether at least one relevant item is in top-K).
    
    Args:
        y_true: Binary ground truth (0 or 1)
        y_pred: Predicted scores
        k: Cut-off rank
        
    Returns:
        Hit Rate@K score
    """
    _, indices = torch.sort(y_pred, descending=True)
    y_true_sorted = y_true[indices][:k]
    
    return float(torch.sum(y_true_sorted) > 0)


def mrr(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Mean Reciprocal Rank.
    
    Args:
        y_true: Binary ground truth (0 or 1)
        y_pred: Predicted scores
        
    Returns:
        MRR score
    """
    _, indices = torch.sort(y_pred, descending=True)
    y_true_sorted = y_true[indices]
    
    # Find first relevant item
    first_relevant = torch.argmax(y_true_sorted.float())
    
    if y_true_sorted[first_relevant] == 0:
        return 0.0
    
    return 1.0 / (first_relevant.item() + 1)
