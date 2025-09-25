"""
Unit tests for conversion modeling utilities.
"""

import pytest
import torch
import numpy as np
import pandas as pd
from chameleo.conversion import ConversionDataGenerator, ConversionEvaluator


class TestConversionDataGenerator:
    """Test conversion data generator."""
    
    def test_initialization(self):
        """Test generator initialization."""
        config = {
            'n_users': 100,
            'n_contents': 50,
            'n_impressions': 1000,
            'conversion_rate': 0.1,
            'random_seed': 42
        }
        generator = ConversionDataGenerator(config)
        
        assert generator.n_users == 100
        assert generator.n_contents == 50
        assert generator.n_impressions == 1000
        assert generator.conversion_rate == 0.1
    
    def test_generate_user_data(self, small_data_generator):
        """Test user data generation."""
        users_df = small_data_generator.generate_user_data()
        
        assert len(users_df) == 100
        assert 'user_id' in users_df.columns
        assert 'age' in users_df.columns
        assert 'gender' in users_df.columns
        assert 'country' in users_df.columns
        assert 'language' in users_df.columns
        
        # Check data ranges
        assert users_df['age'].min() >= 18
        assert users_df['age'].max() <= 80
        assert users_df['gender'].isin([0, 1]).all()
        assert users_df['device_type'].isin([0, 1]).all()
    
    def test_generate_content_data(self, small_data_generator):
        """Test content data generation."""
        contents_df = small_data_generator.generate_content_data()
        
        assert len(contents_df) == 50
        assert 'content_id' in contents_df.columns
        assert 'content_type' in contents_df.columns
        assert 'popularity' in contents_df.columns
        assert 'recency' in contents_df.columns
        
        # Check data ranges
        assert contents_df['popularity'].min() >= 0
        assert contents_df['popularity'].max() <= 1
        assert contents_df['recency'].min() >= 0
        assert contents_df['recency'].max() <= 1
        assert contents_df['content_type'].isin(range(10)).all()
    
    def test_generate_impressions(self, small_data_generator, sample_data):
        """Test impression generation."""
        users_df, contents_df, _, _, _ = sample_data
        impressions_df = small_data_generator.generate_impressions(users_df, contents_df)
        
        assert len(impressions_df) > 0
        assert 'user_id' in impressions_df.columns
        assert 'content_id' in impressions_df.columns
        assert 'timestamp' in impressions_df.columns
        assert 'compatibility_score' in impressions_df.columns
        
        # Check user and content IDs are valid
        assert impressions_df['user_id'].min() >= 0
        assert impressions_df['user_id'].max() < 100
        assert impressions_df['content_id'].min() >= 0
        assert impressions_df['content_id'].max() < 50
        
        # Check compatibility scores
        assert impressions_df['compatibility_score'].min() >= 0
        assert impressions_df['compatibility_score'].max() <= 1
    
    def test_generate_conversions(self, small_data_generator, sample_data):
        """Test conversion generation."""
        users_df, contents_df, impressions_df, _, _ = sample_data
        conversions_df = small_data_generator.generate_conversions(impressions_df, users_df, contents_df)
        
        assert len(conversions_df) > 0
        assert 'user_id' in conversions_df.columns
        assert 'content_id' in conversions_df.columns
        assert 'impression_timestamp' in conversions_df.columns
        assert 'conversion_timestamp' in conversions_df.columns
        assert 'conversion_value' in conversions_df.columns
        
        # Check conversion rate is reasonable
        conversion_rate = len(conversions_df) / len(impressions_df)
        assert 0 < conversion_rate < 0.5  # Should be reasonable conversion rate
    
    def test_generate_historical_data(self, small_data_generator, sample_data):
        """Test historical data generation."""
        users_df, contents_df, _, _, _ = sample_data
        historical_data = small_data_generator.generate_historical_data(users_df, contents_df)
        
        assert len(historical_data) == 100  # One entry per user
        
        for user_id, data in historical_data.items():
            assert 'historical_content' in data
            assert 'session_mask' in data
            
            # Check shapes
            assert data['historical_content'].shape[0] == 50  # max_historical_items
            assert data['historical_content'].shape[1] == 64  # historical_content_dim
            assert data['session_mask'].shape[0] == 10  # max_session_items
    
    def test_generate_complete_dataset(self, small_data_generator):
        """Test complete dataset generation."""
        users_df, contents_df, impressions_df, conversions_df, historical_data = small_data_generator.generate_complete_dataset()
        
        # Check all components are generated
        assert len(users_df) == 100
        assert len(contents_df) == 50
        assert len(impressions_df) > 0
        assert len(conversions_df) > 0
        assert len(historical_data) == 100
        
        # Check conversion rate
        conversion_rate = len(conversions_df) / len(impressions_df)
        assert 0 < conversion_rate < 0.5
    
    def test_reproducibility(self):
        """Test that generation is reproducible with same seed."""
        config1 = {
            'n_users': 50,
            'n_contents': 25,
            'n_impressions': 500,
            'conversion_rate': 0.1,
            'random_seed': 42
        }
        config2 = config1.copy()
        
        generator1 = ConversionDataGenerator(config1)
        generator2 = ConversionDataGenerator(config2)
        
        users1 = generator1.generate_user_data()
        users2 = generator2.generate_user_data()
        
        # Should be identical with same seed
        pd.testing.assert_frame_equal(users1, users2)


class TestConversionEvaluator:
    """Test conversion evaluator."""
    
    def test_initialization(self):
        """Test evaluator initialization."""
        evaluator = ConversionEvaluator()
        assert evaluator.metrics == {}
    
    def test_evaluate_conversion_model(self, conversion_model, sample_batch, device):
        """Test conversion model evaluation."""
        from torch.utils.data import DataLoader, TensorDataset
        
        user_features, content_features, targets = sample_batch
        
        # Create a simple dataset
        class SimpleDataset:
            def __init__(self, user_features, content_features, targets):
                self.user_features = user_features
                self.content_features = content_features
                self.targets = targets
            
            def __len__(self):
                return len(self.targets)
            
            def __getitem__(self, idx):
                return (
                    {k: v[idx] for k, v in self.user_features.items()},
                    {k: v[idx] for k, v in self.content_features.items()},
                    self.targets[idx]
                )
        
        dataset = SimpleDataset(user_features, content_features, targets)
        data_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        evaluator = ConversionEvaluator()
        metrics = evaluator.evaluate_conversion_model(conversion_model, data_loader, device)
        
        # Check that metrics are computed
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'auc_roc' in metrics
        assert 'log_loss' in metrics
        
        # Check metric ranges
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1_score'] <= 1
        assert 0 <= metrics['auc_roc'] <= 1
        assert metrics['log_loss'] >= 0
    
    def test_compute_conversion_metrics(self):
        """Test conversion-specific metrics computation."""
        evaluator = ConversionEvaluator()
        
        predictions = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.8])
        targets = np.array([0, 0, 1, 1, 0, 1])
        
        metrics = evaluator._compute_conversion_metrics(predictions, targets)
        
        assert 'conversion_rate_ratio' in metrics
        assert 'brier_score' in metrics
        assert 'expected_calibration_error' in metrics
        
        # Check metric values are reasonable
        assert metrics['conversion_rate_ratio'] > 0
        assert metrics['brier_score'] >= 0
        assert metrics['expected_calibration_error'] >= 0
    
    def test_compute_calibration_metrics(self):
        """Test calibration metrics computation."""
        evaluator = ConversionEvaluator()
        
        predictions = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.8])
        targets = np.array([0, 0, 1, 1, 0, 1])
        
        metrics = evaluator._compute_calibration_metrics(predictions, targets)
        
        assert 'brier_score' in metrics
        assert 'expected_calibration_error' in metrics
        
        # Check metric values are reasonable
        assert metrics['brier_score'] >= 0
        assert metrics['expected_calibration_error'] >= 0
        assert metrics['brier_score'] <= 1
        assert metrics['expected_calibration_error'] <= 1
    
    def test_compute_embedding_metrics(self):
        """Test embedding quality metrics computation."""
        evaluator = ConversionEvaluator()
        
        user_embeddings = torch.randn(100, 64)
        content_embeddings = torch.randn(100, 64)
        targets = torch.randint(0, 2, (100,)).float()
        
        metrics = evaluator._compute_embedding_metrics(user_embeddings, content_embeddings, targets)
        
        assert 'avg_similarity_positive' in metrics
        assert 'avg_similarity_negative' in metrics
        assert 'similarity_separation' in metrics
        assert 'user_embedding_norm_mean' in metrics
        assert 'content_embedding_norm_mean' in metrics
        
        # Check metric values are reasonable
        assert metrics['user_embedding_norm_mean'] > 0
        assert metrics['content_embedding_norm_mean'] > 0
    
    def test_compute_ranking_metrics(self):
        """Test ranking metrics computation."""
        evaluator = ConversionEvaluator()
        
        user_embeddings = torch.randn(100, 64)
        content_embeddings = torch.randn(100, 64)
        user_ids = [i // 10 for i in range(100)]  # 10 users
        content_ids = list(range(100))
        relevance_scores = torch.randint(0, 2, (100,)).float()
        
        metrics = evaluator.compute_ranking_metrics(
            user_embeddings, content_embeddings, user_ids, content_ids, relevance_scores, k=5
        )
        
        assert 'precision_at_k' in metrics
        assert 'recall_at_k' in metrics
        assert 'avg_relevance' in metrics
        
        # Check metric values are reasonable
        assert 0 <= metrics['precision_at_k'] <= 1
        assert 0 <= metrics['recall_at_k'] <= 1
        assert 0 <= metrics['avg_relevance'] <= 1
