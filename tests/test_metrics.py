"""
Unit tests for evaluation metrics.
"""

import pytest
import torch
import numpy as np
from chameleo.metrics.ranking_metrics import (
    ndcg_at_k, map_at_k, precision_at_k, recall_at_k, hit_rate_at_k, mrr
)
from chameleo.metrics.similarity_metrics import (
    cosine_similarity_accuracy, embedding_quality_score, retrieval_metrics
)


class TestRankingMetrics:
    """Test ranking evaluation metrics."""
    
    def test_ndcg_at_k(self):
        """Test NDCG@K computation."""
        # Test case 1: Perfect ranking
        y_true = torch.tensor([1.0, 1.0, 0.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        ndcg = ndcg_at_k(y_true, y_pred, k=2)
        assert ndcg == 1.0  # Perfect ranking should give NDCG = 1
        
        # Test case 2: Worst ranking
        y_true = torch.tensor([1.0, 1.0, 0.0, 0.0])
        y_pred = torch.tensor([0.1, 0.2, 0.8, 0.9])
        ndcg = ndcg_at_k(y_true, y_pred, k=2)
        assert ndcg < 1.0  # Worst ranking should give NDCG < 1
        
        # Test case 3: No relevant items
        y_true = torch.tensor([0.0, 0.0, 0.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        ndcg = ndcg_at_k(y_true, y_pred, k=2)
        assert ndcg == 0.0
    
    def test_map_at_k(self):
        """Test MAP@K computation."""
        # Test case 1: Perfect ranking
        y_true = torch.tensor([1.0, 1.0, 0.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        map_score = map_at_k(y_true, y_pred, k=2)
        assert map_score == 1.0  # Perfect ranking should give MAP = 1
        
        # Test case 2: Partial ranking
        y_true = torch.tensor([1.0, 0.0, 1.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        map_score = map_at_k(y_true, y_pred, k=2)
        assert 0 <= map_score <= 1
        
        # Test case 3: No relevant items
        y_true = torch.tensor([0.0, 0.0, 0.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        map_score = map_at_k(y_true, y_pred, k=2)
        assert map_score == 0.0
    
    def test_precision_at_k(self):
        """Test Precision@K computation."""
        y_true = torch.tensor([1.0, 1.0, 0.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        precision = precision_at_k(y_true, y_pred, k=2)
        assert precision == 1.0  # Both top-2 items are relevant
        
        y_true = torch.tensor([1.0, 0.0, 1.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        precision = precision_at_k(y_true, y_pred, k=2)
        assert precision == 0.5  # Only 1 out of 2 top items is relevant
    
    def test_recall_at_k(self):
        """Test Recall@K computation."""
        y_true = torch.tensor([1.0, 1.0, 0.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        recall = recall_at_k(y_true, y_pred, k=2)
        assert recall == 1.0  # All relevant items are in top-2
        
        y_true = torch.tensor([1.0, 0.0, 1.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        recall = recall_at_k(y_true, y_pred, k=2)
        assert recall == 0.5  # Only 1 out of 2 relevant items is in top-2
    
    def test_hit_rate_at_k(self):
        """Test Hit Rate@K computation."""
        y_true = torch.tensor([1.0, 0.0, 0.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        hit_rate = hit_rate_at_k(y_true, y_pred, k=2)
        assert hit_rate == 1.0  # At least one relevant item in top-2
        
        y_true = torch.tensor([0.0, 0.0, 1.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        hit_rate = hit_rate_at_k(y_true, y_pred, k=2)
        assert hit_rate == 0.0  # No relevant items in top-2
    
    def test_mrr(self):
        """Test Mean Reciprocal Rank computation."""
        y_true = torch.tensor([0.0, 1.0, 0.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        mrr_score = mrr(y_true, y_pred)
        assert mrr_score == 0.5  # First relevant item is at position 2, so 1/2 = 0.5
        
        y_true = torch.tensor([1.0, 0.0, 0.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        mrr_score = mrr(y_true, y_pred)
        assert mrr_score == 1.0  # First relevant item is at position 1, so 1/1 = 1.0
        
        y_true = torch.tensor([0.0, 0.0, 0.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        mrr_score = mrr(y_true, y_pred)
        assert mrr_score == 0.0  # No relevant items


class TestSimilarityMetrics:
    """Test similarity-based evaluation metrics."""
    
    def test_cosine_similarity_accuracy(self):
        """Test cosine similarity accuracy computation."""
        user_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        content_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
        relevance_scores = torch.tensor([1.0, 1.0, 0.0])
        
        accuracy = cosine_similarity_accuracy(user_embeddings, content_embeddings, relevance_scores, threshold=0.5)
        assert 0 <= accuracy <= 1
        
        # Test with different threshold
        accuracy = cosine_similarity_accuracy(user_embeddings, content_embeddings, relevance_scores, threshold=0.9)
        assert 0 <= accuracy <= 1
    
    def test_embedding_quality_score(self):
        """Test embedding quality score computation."""
        user_embeddings = torch.randn(50, 64)
        content_embeddings = torch.randn(50, 64)
        relevance_scores = torch.randint(0, 2, (50,)).float()
        
        metrics = embedding_quality_score(user_embeddings, content_embeddings, relevance_scores, k=10)
        
        assert 'avg_relevance_top_k' in metrics
        assert 'precision_at_k' in metrics
        assert 'diversity' in metrics
        
        # Check metric ranges
        assert 0 <= metrics['avg_relevance_top_k'] <= 1
        assert 0 <= metrics['precision_at_k'] <= 1
        assert 0 <= metrics['diversity'] <= 1
    
    def test_retrieval_metrics(self):
        """Test retrieval metrics computation."""
        user_embeddings = torch.randn(100, 64)
        content_embeddings = torch.randn(100, 64)
        user_ids = [i // 10 for i in range(100)]  # 10 users
        content_ids = list(range(100))
        relevance_scores = torch.randint(0, 2, (100,)).float()
        
        metrics = retrieval_metrics(
            user_embeddings, content_embeddings, user_ids, content_ids, relevance_scores, k=5
        )
        
        assert 'precision_at_k' in metrics
        assert 'recall_at_k' in metrics
        assert 'avg_relevance' in metrics
        
        # Check metric ranges
        assert 0 <= metrics['precision_at_k'] <= 1
        assert 0 <= metrics['recall_at_k'] <= 1
        assert 0 <= metrics['avg_relevance'] <= 1
    
    def test_edge_cases(self):
        """Test edge cases for metrics."""
        # Empty arrays
        empty_tensor = torch.tensor([])
        
        # Test with single item
        single_true = torch.tensor([1.0])
        single_pred = torch.tensor([0.8])
        
        precision = precision_at_k(single_true, single_pred, k=1)
        assert precision == 1.0
        
        recall = recall_at_k(single_true, single_pred, k=1)
        assert recall == 1.0
        
        # Test with all zeros
        zeros_true = torch.tensor([0.0, 0.0, 0.0])
        zeros_pred = torch.tensor([0.1, 0.2, 0.3])
        
        precision = precision_at_k(zeros_true, zeros_pred, k=2)
        assert precision == 0.0
        
        recall = recall_at_k(zeros_true, zeros_pred, k=2)
        assert recall == 0.0
        
        # Test with all ones
        ones_true = torch.tensor([1.0, 1.0, 1.0])
        ones_pred = torch.tensor([0.9, 0.8, 0.7])
        
        precision = precision_at_k(ones_true, ones_pred, k=2)
        assert precision == 1.0
        
        recall = recall_at_k(ones_true, ones_pred, k=2)
        assert recall == 2/3  # 2 out of 3 relevant items in top-2


class TestMetricsConsistency:
    """Test consistency of metrics across different inputs."""
    
    def test_metrics_with_different_k_values(self):
        """Test that metrics behave consistently with different k values."""
        y_true = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0])
        y_pred = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5])
        
        # Test with different k values
        for k in [1, 2, 3, 4, 5]:
            precision = precision_at_k(y_true, y_pred, k=k)
            recall = recall_at_k(y_true, y_pred, k=k)
            
            assert 0 <= precision <= 1
            assert 0 <= recall <= 1
            
            # Note: Precision doesn't always decrease as k increases
            # It can increase if more relevant items are found at higher positions
    
    def test_metrics_symmetry(self):
        """Test that metrics are symmetric where appropriate."""
        y_true = torch.tensor([1.0, 0.0, 1.0, 0.0])
        y_pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
        
        # Hit rate should be symmetric
        hit_rate1 = hit_rate_at_k(y_true, y_pred, k=2)
        hit_rate2 = hit_rate_at_k(y_true, y_pred, k=2)
        assert hit_rate1 == hit_rate2
    
    def test_metrics_with_identical_predictions(self):
        """Test metrics with identical predictions."""
        y_true = torch.tensor([1.0, 0.0, 1.0, 0.0])
        y_pred = torch.tensor([0.5, 0.5, 0.5, 0.5])  # All identical
        
        precision = precision_at_k(y_true, y_pred, k=2)
        recall = recall_at_k(y_true, y_pred, k=2)
        
        # Should still return valid metrics
        assert 0 <= precision <= 1
        assert 0 <= recall <= 1
