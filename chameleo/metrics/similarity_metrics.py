"""
Similarity-specific evaluation metrics for two-tower models.
"""

import torch
import numpy as np
from typing import List, Tuple, Dict, Any
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors


def cosine_similarity_accuracy(user_embeddings: torch.Tensor, 
                              content_embeddings: torch.Tensor,
                              relevance_scores: torch.Tensor,
                              threshold: float = 0.5) -> float:
    """
    Compute accuracy based on cosine similarity threshold.
    
    Args:
        user_embeddings: User embeddings (n_samples, embed_dim)
        content_embeddings: Content embeddings (n_samples, embed_dim)
        relevance_scores: Ground truth relevance scores (n_samples,)
        threshold: Similarity threshold for positive prediction
        
    Returns:
        Accuracy score
    """
    similarities = torch.cosine_similarity(user_embeddings, content_embeddings, dim=1)
    predictions = (similarities > threshold).float()
    ground_truth = (relevance_scores > threshold).float()
    
    accuracy = (predictions == ground_truth).float().mean().item()
    return accuracy


def embedding_quality_score(user_embeddings: torch.Tensor,
                           content_embeddings: torch.Tensor,
                           relevance_scores: torch.Tensor,
                           k: int = 10) -> Dict[str, float]:
    """
    Evaluate embedding quality using various metrics.
    
    Args:
        user_embeddings: User embeddings (n_samples, embed_dim)
        content_embeddings: Content embeddings (n_samples, embed_dim)
        relevance_scores: Ground truth relevance scores (n_samples,)
        k: Number of nearest neighbors to consider
        
    Returns:
        Dictionary of quality metrics
    """
    # Convert to numpy for sklearn compatibility
    user_emb_np = user_embeddings.detach().cpu().numpy()
    content_emb_np = content_embeddings.detach().cpu().numpy()
    relevance_np = relevance_scores.detach().cpu().numpy()
    
    # Compute pairwise similarities
    similarities = cosine_similarity(user_emb_np, content_emb_np)
    
    # For each user, find top-k most similar content
    top_k_indices = np.argsort(similarities, axis=1)[:, -k:]
    
    # Compute metrics
    metrics = {}
    
    # Average relevance of top-k items
    top_k_relevance = np.array([relevance_np[indices] for indices in top_k_indices])
    metrics['avg_relevance_top_k'] = np.mean(top_k_relevance)
    
    # Precision@k for relevant items (threshold = 0.5)
    relevant_mask = relevance_np > 0.5
    precision_at_k = np.mean([
        np.sum(relevant_mask[indices]) / k 
        for indices in top_k_indices
    ])
    metrics['precision_at_k'] = precision_at_k
    
    # Diversity: average pairwise distance among top-k items
    diversity_scores = []
    for indices in top_k_indices:
        if len(indices) > 1:
            content_subset = content_emb_np[indices]
            pairwise_distances = cosine_similarity(content_subset)
            # Remove diagonal (self-similarity)
            mask = ~np.eye(pairwise_distances.shape[0], dtype=bool)
            diversity = 1 - np.mean(pairwise_distances[mask])  # Higher = more diverse
            diversity_scores.append(diversity)
    
    metrics['diversity'] = np.mean(diversity_scores) if diversity_scores else 0.0
    
    return metrics


def retrieval_metrics(user_embeddings: torch.Tensor,
                     content_embeddings: torch.Tensor,
                     user_ids: List[int],
                     content_ids: List[int],
                     relevance_scores: torch.Tensor,
                     k: int = 10) -> Dict[str, float]:
    """
    Compute retrieval metrics for two-tower models.
    
    Args:
        user_embeddings: User embeddings (n_samples, embed_dim)
        content_embeddings: Content embeddings (n_samples, embed_dim)
        user_ids: List of user IDs
        content_ids: List of content IDs
        relevance_scores: Ground truth relevance scores (n_samples,)
        k: Number of items to retrieve
        
    Returns:
        Dictionary of retrieval metrics
    """
    # Convert to numpy
    user_emb_np = user_embeddings.detach().cpu().numpy()
    content_emb_np = content_embeddings.detach().cpu().numpy()
    relevance_np = relevance_scores.detach().cpu().numpy()
    
    # Group by user
    user_to_indices = {}
    for i, user_id in enumerate(user_ids):
        if user_id not in user_to_indices:
            user_to_indices[user_id] = []
        user_to_indices[user_id].append(i)
    
    # Compute metrics per user
    user_metrics = []
    
    for user_id, indices in user_to_indices.items():
        if len(indices) < 2:  # Skip users with too few interactions
            continue
        
        user_emb = user_emb_np[indices[0]]  # Use first embedding for this user
        user_content_embs = content_emb_np[indices]
        user_relevance = relevance_np[indices]
        
        # Compute similarities
        similarities = cosine_similarity([user_emb], user_content_embs)[0]
        
        # Get top-k indices
        top_k_indices = np.argsort(similarities)[-k:]
        
        # Compute precision@k
        precision = np.sum(user_relevance[top_k_indices] > 0.5) / k
        
        # Compute recall@k
        total_relevant = np.sum(user_relevance > 0.5)
        if total_relevant > 0:
            recall = np.sum(user_relevance[top_k_indices] > 0.5) / total_relevant
        else:
            recall = 0.0
        
        user_metrics.append({
            'precision_at_k': precision,
            'recall_at_k': recall,
            'avg_relevance': np.mean(user_relevance[top_k_indices])
        })
    
    # Aggregate metrics
    if not user_metrics:
        return {'precision_at_k': 0.0, 'recall_at_k': 0.0, 'avg_relevance': 0.0}
    
    aggregated = {}
    for key in user_metrics[0].keys():
        aggregated[key] = np.mean([m[key] for m in user_metrics])
    
    return aggregated
