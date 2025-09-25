"""
Integration tests for the complete workflow.
"""

import pytest
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from chameleo.models import TwoTowerModel, ConversionTwoTowerModel
from chameleo.conversion import ConversionDataGenerator, ConversionEvaluator
from chameleo.benchmarks import BenchmarkRunner, ConversionTrainer
from chameleo.metrics import *


class TestEndToEndWorkflow:
    """Test complete end-to-end workflow."""
    
    def test_complete_conversion_modeling_workflow(self, device):
        """Test complete workflow from data generation to model evaluation."""
        # Step 1: Generate synthetic data
        config = {
            'n_users': 100,
            'n_contents': 50,
            'n_impressions': 1000,
            'conversion_rate': 0.1,
            'random_seed': 42
        }
        
        generator = ConversionDataGenerator(config)
        users_df, contents_df, impressions_df, conversions_df, historical_data = generator.generate_complete_dataset()
        
        # Verify data generation
        assert len(users_df) == 100
        assert len(contents_df) == 50
        assert len(impressions_df) > 0
        assert len(conversions_df) > 0
        assert len(historical_data) == 100
        
        # Step 2: Prepare data for modeling
        samples = self._prepare_conversion_data(users_df, contents_df, impressions_df, conversions_df, historical_data)
        
        # Verify data preparation
        assert len(samples) > 0
        assert all('user_features' in sample for sample in samples)
        assert all('content_features' in sample for sample in samples)
        assert all('conversion' in sample for sample in samples)
        
        # Step 3: Create data loaders
        train_loader, val_loader, test_loader = self._create_data_loaders(samples, batch_size=32)
        
        # Verify data loaders
        assert isinstance(train_loader, DataLoader)
        assert isinstance(val_loader, DataLoader)
        assert isinstance(test_loader, DataLoader)
        
        # Step 4: Initialize models (simplified configuration)
        model_config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,  # device_type, screen_width, screen_height
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 64,  # embedding dimension
            'conversion_history_dim': 16,  # conversion history dimension
            'session_intent_dim': 10,  # max_session_items
            'max_historical_items': 50,
            'max_session_items': 10,
            'content_type_dim': 10,  # number of content types
            'content_feature_dim': 2,  # popularity, recency
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [128, 64],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine',
            'use_focal_loss': True
        }
        
        conversion_model = ConversionTwoTowerModel(model_config)
        conversion_model.to(device)
        
        # Step 5: Train model
        trainer = ConversionTrainer(conversion_model, device)
        train_history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=3,  # Minimal for testing
            learning_rate=0.001
        )
        
        # Verify training
        assert 'train_loss' in train_history
        assert 'val_loss' in train_history
        assert len(train_history['train_loss']) == 3
        assert len(train_history['val_loss']) == 3
        
        # Step 6: Evaluate model
        evaluator = ConversionEvaluator()
        test_metrics = evaluator.evaluate_conversion_model(conversion_model, test_loader, device)
        
        # Verify evaluation
        assert 'accuracy' in test_metrics
        assert 'precision' in test_metrics
        assert 'recall' in test_metrics
        assert 'f1_score' in test_metrics
        assert 'auc_roc' in test_metrics
        
        # Verify metric ranges
        assert 0 <= test_metrics['accuracy'] <= 1
        assert 0 <= test_metrics['precision'] <= 1
        assert 0 <= test_metrics['recall'] <= 1
        assert 0 <= test_metrics['f1_score'] <= 1
        assert 0 <= test_metrics['auc_roc'] <= 1
    
    def test_benchmark_comparison_workflow(self, device):
        """Test benchmark comparison workflow."""
        # Generate data
        config = {
            'n_users': 50,
            'n_contents': 25,
            'n_impressions': 500,
            'conversion_rate': 0.1,
            'random_seed': 42
        }
        
        generator = ConversionDataGenerator(config)
        users_df, contents_df, impressions_df, conversions_df, historical_data = generator.generate_complete_dataset()
        
        # Prepare data
        samples = self._prepare_conversion_data(users_df, contents_df, impressions_df, conversions_df, historical_data)
        train_loader, val_loader, test_loader = self._create_data_loaders(samples, batch_size=16)
        
        # Initialize models (simplified configuration)
        model_config = {
            'embedding_dim': 32,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,  # device_type, screen_width, screen_height
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 64,  # embedding dimension
            'conversion_history_dim': 16,  # conversion history dimension
            'session_intent_dim': 10,  # max_session_items
            'max_historical_items': 50,
            'max_session_items': 10,
            'content_type_dim': 10,  # number of content types
            'content_feature_dim': 2,  # popularity, recency
            'user_tower_hidden_dims': [64, 32],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine'
        }
        
        # Create different models
        standard_model = TwoTowerModel(model_config)
        conversion_model = ConversionTwoTowerModel({**model_config, 'use_focal_loss': True})
        
        models = {
            'StandardTwoTower': standard_model,
            'ConversionTwoTower': conversion_model
        }
        
        # Run benchmark
        runner = BenchmarkRunner(models, device)
        results = runner.run_benchmark(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=2  # Minimal for testing
        )
        
        # Verify results
        assert len(results) == 2
        assert 'StandardTwoTower' in results
        assert 'ConversionTwoTower' in results
        
        for model_name, model_results in results.items():
            assert 'train_history' in model_results
            assert 'test_metrics' in model_results
            assert 'model_params' in model_results
            assert 'config' in model_results
            
            # Check that metrics are reasonable
            test_metrics = model_results['test_metrics']
            assert 0 <= test_metrics['accuracy'] <= 1
            assert 0 <= test_metrics['precision'] <= 1
            assert 0 <= test_metrics['recall'] <= 1
        
        # Test model comparison
        comparison_df = runner.compare_models(['auc_roc', 'accuracy', 'f1_score'])
        assert len(comparison_df) == 2
        assert 'model' in comparison_df.columns
        assert 'auc_roc' in comparison_df.columns
        assert 'accuracy' in comparison_df.columns
        assert 'f1_score' in comparison_df.columns
        
        # Test best model selection
        best_model = runner.get_best_model('auc_roc', higher_is_better=True)
        assert best_model in ['StandardTwoTower', 'ConversionTwoTower']
    
    def test_metrics_integration(self, device):
        """Test integration of different metrics."""
        # Generate data
        config = {
            'n_users': 50,
            'n_contents': 25,
            'n_impressions': 500,
            'conversion_rate': 0.1,
            'random_seed': 42
        }
        
        generator = ConversionDataGenerator(config)
        users_df, contents_df, impressions_df, conversions_df, historical_data = generator.generate_complete_dataset()
        
        # Prepare data
        samples = self._prepare_conversion_data(users_df, contents_df, impressions_df, conversions_df, historical_data)
        train_loader, val_loader, test_loader = self._create_data_loaders(samples, batch_size=16)
        
        # Train model (simplified configuration)
        model_config = {
            'embedding_dim': 32,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,  # device_type, screen_width, screen_height
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 64,  # embedding dimension
            'conversion_history_dim': 16,  # conversion history dimension
            'session_intent_dim': 10,  # max_session_items
            'max_historical_items': 50,
            'max_session_items': 10,
            'content_type_dim': 10,  # number of content types
            'content_feature_dim': 2,  # popularity, recency
            'user_tower_hidden_dims': [64, 32],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine',
            'use_focal_loss': True
        }
        
        model = ConversionTwoTowerModel(model_config)
        model.to(device)
        
        trainer = ConversionTrainer(model, device)
        trainer.train(train_loader=train_loader, val_loader=val_loader, epochs=2)
        
        # Test different metrics
        evaluator = ConversionEvaluator()
        
        # Test conversion metrics
        conversion_metrics = evaluator.evaluate_conversion_model(model, test_loader, device)
        assert 'accuracy' in conversion_metrics
        assert 'auc_roc' in conversion_metrics
        
        # Test ranking metrics
        user_embeddings = []
        content_embeddings = []
        user_ids = []
        content_ids = []
        relevance_scores = []
        
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                user_features, content_features, targets = batch
                user_features = {k: v.to(device) for k, v in user_features.items()}
                content_features = {k: v.to(device) for k, v in content_features.items()}
                
                user_emb = model.get_user_embedding(user_features)
                content_emb = model.get_content_embedding(content_features)
                
                user_embeddings.append(user_emb.cpu())
                content_embeddings.append(content_emb.cpu())
                user_ids.extend([i % 10 for i in range(len(targets))])  # 10 users
                content_ids.extend(list(range(len(targets))))
                relevance_scores.append(targets)
        
        user_embeddings = torch.cat(user_embeddings, dim=0)
        content_embeddings = torch.cat(content_embeddings, dim=0)
        relevance_scores = torch.cat(relevance_scores, dim=0)
        
        # Test ranking metrics
        ranking_metrics = evaluator.compute_ranking_metrics(
            user_embeddings, content_embeddings, user_ids, content_ids, relevance_scores, k=5
        )
        assert 'precision_at_k' in ranking_metrics
        assert 'recall_at_k' in ranking_metrics
        assert 'avg_relevance' in ranking_metrics
        
        # Test similarity metrics
        similarity_accuracy = cosine_similarity_accuracy(user_embeddings, content_embeddings, relevance_scores)
        assert 0 <= similarity_accuracy <= 1
        
        embedding_quality = embedding_quality_score(user_embeddings, content_embeddings, relevance_scores)
        assert 'avg_relevance_top_k' in embedding_quality
        assert 'precision_at_k' in embedding_quality
        assert 'diversity' in embedding_quality
    
    def _prepare_conversion_data(self, users_df, contents_df, impressions_df, conversions_df, historical_data):
        """Prepare data for conversion modeling (simplified version)."""
        samples = []
        
        # Helper functions for encoding
        def encode_country(country):
            countries = ['US', 'UK', 'CA', 'AU', 'DE', 'FR', 'ES', 'IT', 'BR', 'MX']
            encoding = np.zeros(10)
            if country in countries:
                encoding[countries.index(country)] = 1.0
            return encoding
        
        def encode_language(language):
            languages = ['en', 'es', 'fr', 'de', 'it', 'pt', 'nl', 'sv', 'no', 'da']
            encoding = np.zeros(8)  # Only 8 languages in simplified version
            if language in languages[:8]:
                encoding[languages.index(language)] = 1.0
            return encoding
        
        # Add positive samples (conversions)
        for _, conv in conversions_df.iterrows():
            user_id = conv['user_id']
            content_id = conv['content_id']
            
            user = users_df.iloc[user_id]
            content = contents_df.iloc[content_id]
            
            user_features = {
                'demographics': np.array([
                    user['age'] / 100,
                    user['gender']
                ]),
                'device_info': np.array([
                    user['device_type'],
                    user['screen_width'] / 2000,
                    user['screen_height'] / 2000
                ]),
                'country': encode_country(user['country']),
                'language': encode_language(user['language']),
                'historical_content': historical_data[user_id]['historical_content'].mean(axis=0),
                'session_intent': historical_data[user_id]['session_mask'],  # Use all session items
                'conversion_history': np.zeros(16)  # Dummy conversion history for simplified model
            }
            
            content_features = {
                'content_type': np.zeros(10)  # One-hot encoding for content type
            }
            content_features['content_type'][int(content['content_type'])] = 1.0
            
            content_features.update({
                'features': np.array([content['popularity'], content['recency']])
            })
            
            samples.append({
                'user_features': user_features,
                'content_features': content_features,
                'conversion': 1.0,
                'user_id': user_id,
                'content_id': content_id
            })
        
        # Add negative samples (impressions without conversions)
        conversion_pairs = set(zip(conversions_df['user_id'], conversions_df['content_id']))
        negative_impressions = impressions_df[~impressions_df[['user_id', 'content_id']].apply(tuple, axis=1).isin(conversion_pairs)]
        
        # Sample some negative impressions
        n_negatives = min(len(conversions_df) * 2, len(negative_impressions))
        negative_impressions = negative_impressions.sample(n=n_negatives, random_state=42)
        
        for _, imp in negative_impressions.iterrows():
            user_id = imp['user_id']
            content_id = imp['content_id']
            
            user = users_df.iloc[user_id]
            content = contents_df.iloc[content_id]
            
            user_features = {
                'demographics': np.array([
                    user['age'] / 100,
                    user['gender']
                ]),
                'device_info': np.array([
                    user['device_type'],
                    user['screen_width'] / 2000,
                    user['screen_height'] / 2000
                ]),
                'country': encode_country(user['country']),
                'language': encode_language(user['language']),
                'historical_content': historical_data[user_id]['historical_content'].mean(axis=0),
                'session_intent': historical_data[user_id]['session_mask'],  # Use all session items
                'conversion_history': np.zeros(16)  # Dummy conversion history for simplified model
            }
            
            content_features = {
                'content_type': np.zeros(10)  # One-hot encoding for content type
            }
            content_features['content_type'][int(content['content_type'])] = 1.0
            
            content_features.update({
                'features': np.array([content['popularity'], content['recency']])
            })
            
            samples.append({
                'user_features': user_features,
                'content_features': content_features,
                'conversion': 0.0,
                'user_id': user_id,
                'content_id': content_id
            })
        
        return samples
    
    def _create_data_loaders(self, samples, batch_size=32):
        """Create data loaders from samples."""
        from sklearn.model_selection import train_test_split
        
        # Split data
        train_samples, test_samples = train_test_split(samples, test_size=0.2, random_state=42)
        train_samples, val_samples = train_test_split(train_samples, test_size=0.2, random_state=42)
        
        def collate_fn(batch):
            user_features = {}
            content_features = {}
            conversions = []
            
            for sample in batch:
                for key, value in sample['user_features'].items():
                    if key not in user_features:
                        user_features[key] = []
                    # Handle scalar values properly
                    if np.isscalar(value):
                        user_features[key].append(torch.FloatTensor([value]))
                    else:
                        user_features[key].append(torch.FloatTensor(value))
                
                for key, value in sample['content_features'].items():
                    if key not in content_features:
                        content_features[key] = []
                    # Handle scalar values properly
                    if np.isscalar(value):
                        content_features[key].append(torch.FloatTensor([value]))
                    else:
                        content_features[key].append(torch.FloatTensor(value))
                
                conversions.append(torch.FloatTensor([sample['conversion']]))
            
            for key in user_features:
                user_features[key] = torch.stack(user_features[key])
            
            for key in content_features:
                content_features[key] = torch.stack(content_features[key])
            
            conversions = torch.stack(conversions)
            
            return user_features, content_features, conversions
        
        train_loader = DataLoader(train_samples, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_samples, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        test_loader = DataLoader(test_samples, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        
        return train_loader, val_loader, test_loader
