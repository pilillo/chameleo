"""
Unit tests for simplified model classes.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from chameleo.models import TwoTowerModel, ConversionTwoTowerModel


class TestTwoTowerModel:
    """Test simplified two-tower model."""
    
    def test_initialization(self):
        """Test model initialization."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine'
        }
        
        model = TwoTowerModel(config)
        
        assert model.embedding_dim == 64
        assert model.user_demographic_dim == 2
        assert model.device_info_dim == 3
        assert model.country_dim == 10
        assert model.language_dim == 8
        assert model.historical_content_dim == 32
        assert model.session_intent_dim == 16
        assert model.content_type_dim == 10
        assert model.content_feature_dim == 2
    
    def test_forward_pass(self):
        """Test forward pass."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine'
        }
        
        model = TwoTowerModel(config)
        model.eval()
        
        batch_size = 16
        
        user_features = {
            'demographics': torch.randn(batch_size, 2),  # age, gender only
            'device_info': torch.randn(batch_size, 3),
            'country': torch.randn(batch_size, 10),  # one-hot encoded country
            'language': torch.randn(batch_size, 8),  # one-hot encoded language
            'historical_content': torch.randn(batch_size, 32),
            'session_intent': torch.randn(batch_size, 16),
            'conversion_history': torch.randn(batch_size, 16)  # for conversion models
        }
        
        content_features = {
            'content_type': torch.randn(batch_size, 10),
            'features': torch.randn(batch_size, 2)
        }
        
        with torch.no_grad():
            output = model(user_features, content_features)
        
        assert output.shape == (batch_size, 1)
        assert torch.all(output >= -1) and torch.all(output <= 1)  # Cosine similarity range
    
    def test_user_tower(self):
        """Test user tower forward pass."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine'
        }
        
        model = TwoTowerModel(config)
        model.eval()
        
        batch_size = 16
        user_features = {
            'demographics': torch.randn(batch_size, 2),  # age, gender only
            'device_info': torch.randn(batch_size, 3),
            'country': torch.randn(batch_size, 10),  # one-hot encoded country
            'language': torch.randn(batch_size, 8),  # one-hot encoded language
            'historical_content': torch.randn(batch_size, 32),
            'session_intent': torch.randn(batch_size, 16),
            'conversion_history': torch.randn(batch_size, 16)  # for conversion models
        }
        
        with torch.no_grad():
            user_emb = model.forward_user_tower(user_features)
        
        assert user_emb.shape == (batch_size, 64)
    
    def test_content_tower(self):
        """Test content tower forward pass."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine'
        }
        
        model = TwoTowerModel(config)
        model.eval()
        
        batch_size = 16
        content_features = {
            'content_type': torch.randn(batch_size, 10),
            'features': torch.randn(batch_size, 2)
        }
        
        with torch.no_grad():
            content_emb = model.forward_content_tower(content_features)
        
        assert content_emb.shape == (batch_size, 64)
    
    def test_get_embeddings(self):
        """Test embedding extraction methods."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine'
        }
        
        model = TwoTowerModel(config)
        model.eval()
        
        batch_size = 16
        user_features = {
            'demographics': torch.randn(batch_size, 2),  # age, gender only
            'device_info': torch.randn(batch_size, 3),
            'country': torch.randn(batch_size, 10),  # one-hot encoded country
            'language': torch.randn(batch_size, 8),  # one-hot encoded language
            'historical_content': torch.randn(batch_size, 32),
            'session_intent': torch.randn(batch_size, 16),
            'conversion_history': torch.randn(batch_size, 16)  # for conversion models
        }
        
        content_features = {
            'content_type': torch.randn(batch_size, 10),
            'features': torch.randn(batch_size, 2)
        }
        
        with torch.no_grad():
            user_emb = model.get_user_embedding(user_features)
            content_emb = model.get_content_embedding(content_features)
        
        assert user_emb.shape == (batch_size, 64)
        assert content_emb.shape == (batch_size, 64)


class TestConversionTwoTowerModel:
    """Test simplified conversion two-tower model."""
    
    def test_initialization(self):
        """Test model initialization."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'conversion_history_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine',
            'use_focal_loss': True,
            'focal_alpha': 0.25,
            'focal_gamma': 2.0
        }
        
        model = ConversionTwoTowerModel(config)
        
        assert model.embedding_dim == 64
        assert model.conversion_history_dim == 16
        assert model.use_focal_loss == True
        assert model.focal_alpha == 0.25
        assert model.focal_gamma == 2.0
    
    def test_forward_pass(self):
        """Test forward pass."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'conversion_history_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine',
            'use_focal_loss': True
        }
        
        model = ConversionTwoTowerModel(config)
        model.eval()
        
        batch_size = 16
        
        user_features = {
            'demographics': torch.randn(batch_size, 2),  # age, gender only
            'device_info': torch.randn(batch_size, 3),
            'country': torch.randn(batch_size, 10),  # one-hot encoded country
            'language': torch.randn(batch_size, 8),  # one-hot encoded language
            'historical_content': torch.randn(batch_size, 32),
            'session_intent': torch.randn(batch_size, 16),
            'conversion_history': torch.randn(batch_size, 16)
        }
        
        content_features = {
            'content_type': torch.randn(batch_size, 10),
            'features': torch.randn(batch_size, 2)
        }
        
        with torch.no_grad():
            output = model(user_features, content_features)
        
        assert output.shape == (batch_size, 1)
        assert torch.all(output >= 0) and torch.all(output <= 1)  # Sigmoid output
    
    def test_forward_conversion(self):
        """Test conversion-specific forward pass."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'conversion_history_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine',
            'use_focal_loss': True
        }
    
        model = ConversionTwoTowerModel(config)
        model.eval()
        
        batch_size = 16
        
        user_features = {
            'demographics': torch.randn(batch_size, 2),  # age, gender only
            'device_info': torch.randn(batch_size, 3),
            'country': torch.randn(batch_size, 10),  # one-hot encoded country
            'language': torch.randn(batch_size, 8),  # one-hot encoded language
            'historical_content': torch.randn(batch_size, 32),
            'session_intent': torch.randn(batch_size, 16),
            'conversion_history': torch.randn(batch_size, 16)
        }
        
        content_features = {
            'content_type': torch.randn(batch_size, 10),
            'features': torch.randn(batch_size, 2)
        }
        
        with torch.no_grad():
            output = model.forward_conversion(user_features, content_features)
        
        assert output.shape == (batch_size, 1)
        assert torch.all(output >= 0) and torch.all(output <= 1)  # Sigmoid output
    
    def test_focal_loss(self):
        """Test focal loss computation."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'conversion_history_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine',
            'use_focal_loss': True,
            'focal_alpha': 0.25,
            'focal_gamma': 2.0
        }
        
        model = ConversionTwoTowerModel(config)
        
        predictions = torch.rand(32, 1)
        targets = torch.randint(0, 2, (32, 1)).float()
        
        loss = model.focal_loss(predictions, targets)
        
        assert loss.item() >= 0
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
    
    def test_user_tower_with_conversion_history(self):
        """Test user tower with conversion history."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'conversion_history_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine',
            'use_focal_loss': True
        }
        
        model = ConversionTwoTowerModel(config)
        model.eval()
        
        batch_size = 16
        user_features = {
            'demographics': torch.randn(batch_size, 2),  # age, gender only
            'device_info': torch.randn(batch_size, 3),
            'country': torch.randn(batch_size, 10),  # one-hot encoded country
            'language': torch.randn(batch_size, 8),  # one-hot encoded language
            'historical_content': torch.randn(batch_size, 32),
            'session_intent': torch.randn(batch_size, 16),
            'conversion_history': torch.randn(batch_size, 16)
        }
        
        with torch.no_grad():
            user_emb = model.forward_user_tower(user_features)
        
        assert user_emb.shape == (batch_size, 64)
    
    def test_conversion_head(self):
        """Test conversion prediction head."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'conversion_history_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine',
            'use_focal_loss': True
        }
        
        model = ConversionTwoTowerModel(config)
        model.eval()
        
        batch_size = 16
        user_emb = torch.randn(batch_size, 64)
        content_emb = torch.randn(batch_size, 64)
        
        with torch.no_grad():
            combined_emb = torch.cat([user_emb, content_emb], dim=1)
            conversion_logits = model.conversion_head(combined_emb)
            conversion_probs = torch.sigmoid(conversion_logits)
        
        assert conversion_logits.shape == (batch_size, 1)
        assert conversion_probs.shape == (batch_size, 1)
        assert torch.all(conversion_probs >= 0) and torch.all(conversion_probs <= 1)


class TestSimplifiedModelGradients:
    """Test gradient flow in simplified models."""
    
    def test_gradient_flow_simplified_model(self):
        """Test gradient flow in simplified two-tower model."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine'
        }
        
        model = TwoTowerModel(config)
        model.train()
        
        batch_size = 16
        user_features = {
            'demographics': torch.randn(batch_size, 2),  # age, gender only
            'device_info': torch.randn(batch_size, 3),
            'country': torch.randn(batch_size, 10),  # one-hot encoded country
            'language': torch.randn(batch_size, 8),  # one-hot encoded language
            'historical_content': torch.randn(batch_size, 32),
            'session_intent': torch.randn(batch_size, 16),
            'conversion_history': torch.randn(batch_size, 16)  # for conversion models
        }
        
        content_features = {
            'content_type': torch.randn(batch_size, 10),
            'features': torch.randn(batch_size, 2)
        }
        
        targets = torch.randint(0, 2, (batch_size, 1)).float()
        
        # Forward pass
        output = model(user_features, content_features)
        
        # Compute loss
        loss = nn.BCELoss()(torch.sigmoid(output), targets)
        
        # Backward pass
        loss.backward()
        
        # Check gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Gradient is None for {name}"
                assert not torch.all(param.grad == 0), f"Gradient is zero for {name}"
    
    def test_gradient_flow_conversion_model(self):
        """Test gradient flow in simplified conversion model."""
        config = {
            'embedding_dim': 64,
            'user_demographic_dim': 2,  # age, gender only
            'device_info_dim': 3,
            'country_dim': 10,  # number of countries
            'language_dim': 8,  # number of languages
            'historical_content_dim': 32,
            'session_intent_dim': 16,
            'conversion_history_dim': 16,
            'content_type_dim': 10,
            'content_feature_dim': 2,
            'user_tower_hidden_dims': [128, 64],
            'content_tower_hidden_dims': [64, 32],
            'dropout_rate': 0.1,
            'similarity_function': 'cosine',
            'use_focal_loss': True
        }
        
        model = ConversionTwoTowerModel(config)
        model.train()
        
        batch_size = 16
        user_features = {
            'demographics': torch.randn(batch_size, 2),  # age, gender only
            'device_info': torch.randn(batch_size, 3),
            'country': torch.randn(batch_size, 10),  # one-hot encoded country
            'language': torch.randn(batch_size, 8),  # one-hot encoded language
            'historical_content': torch.randn(batch_size, 32),
            'session_intent': torch.randn(batch_size, 16),
            'conversion_history': torch.randn(batch_size, 16)
        }
        
        content_features = {
            'content_type': torch.randn(batch_size, 10),
            'features': torch.randn(batch_size, 2)
        }
        
        targets = torch.randint(0, 2, (batch_size, 1)).float()
        
        # Forward pass
        output = model(user_features, content_features)
        
        # Compute loss
        loss = model.focal_loss(output, targets)
        
        # Backward pass
        loss.backward()
        
        # Check gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Gradient is None for {name}"
                assert not torch.all(param.grad == 0), f"Gradient is zero for {name}"
