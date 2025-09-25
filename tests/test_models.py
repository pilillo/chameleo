"""
Unit tests for model classes.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from chameleo.models import TwoTowerModel, ConversionTwoTowerModel
from chameleo.models.base import BaseTwoTowerModel


class TestBaseTwoTowerModel:
    """Test base two-tower model functionality."""
    
    def test_initialization(self, sample_config):
        """Test model initialization."""
        # Create a concrete implementation for testing
        class TestModel(BaseTwoTowerModel):
            def forward_user_tower(self, user_features):
                return torch.randn(user_features['demographics'].size(0), self.embedding_dim)
            
            def forward_content_tower(self, content_features):
                return torch.randn(content_features['features'].size(0), self.embedding_dim)
        
        model = TestModel(sample_config)
        assert model.embedding_dim == 64
        assert model.similarity_function == 'cosine'
        assert model.device.type in ['cpu', 'cuda']
    
    def test_similarity_functions(self, sample_config, sample_user_features, sample_content_features):
        """Test different similarity functions."""
        class TestModel(BaseTwoTowerModel):
            def forward_user_tower(self, user_features):
                return torch.randn(user_features['demographics'].size(0), self.embedding_dim)
            
            def forward_content_tower(self, content_features):
                return torch.randn(content_features['features'].size(0), self.embedding_dim)
        
        # Test cosine similarity
        config = sample_config.copy()
        config['similarity_function'] = 'cosine'
        model = TestModel(config)
        
        user_emb = torch.randn(5, 64)
        content_emb = torch.randn(5, 64)
        similarity = model.compute_similarity(user_emb, content_emb)
        assert similarity.shape == (5, 1)
        assert torch.all(similarity >= -1) and torch.all(similarity <= 1)
        
        # Test dot product similarity
        config['similarity_function'] = 'dot'
        model = TestModel(config)
        similarity = model.compute_similarity(user_emb, content_emb)
        assert similarity.shape == (5, 1)
        
        # Test euclidean similarity
        config['similarity_function'] = 'euclidean'
        model = TestModel(config)
        similarity = model.compute_similarity(user_emb, content_emb)
        assert similarity.shape == (5, 1)
        assert torch.all(similarity <= 0)  # Negative distance


class TestTwoTowerModel:
    """Test standard two-tower model."""
    
    def test_initialization(self, sample_config):
        """Test model initialization."""
        model = TwoTowerModel(sample_config)
        assert model.embedding_dim == 64
        assert model.user_demographic_dim == 2
        assert model.content_feature_dim == 2
    
    def test_forward_pass(self, two_tower_model, sample_user_features, sample_content_features):
        """Test forward pass."""
        # Remove conversion_history from user features for standard model
        user_features = {k: v for k, v in sample_user_features.items() if k != 'conversion_history'}
        
        model = two_tower_model
        model.eval()
        
        with torch.no_grad():
            output = model(user_features, sample_content_features)
        
        assert output.shape == (32, 1)
        assert torch.all(output >= -1) and torch.all(output <= 1)  # Cosine similarity range
    
    def test_user_tower(self, two_tower_model, sample_user_features):
        """Test user tower forward pass."""
        # Remove conversion_history from user features for standard model
        user_features = {k: v for k, v in sample_user_features.items() if k != 'conversion_history'}
        
        model = two_tower_model
        model.eval()
        
        with torch.no_grad():
            user_emb = model.forward_user_tower(user_features)
        
        assert user_emb.shape == (32, 64)
    
    def test_content_tower(self, two_tower_model, sample_content_features):
        """Test content tower forward pass."""
        model = two_tower_model
        model.eval()
        
        with torch.no_grad():
            content_emb = model.forward_content_tower(sample_content_features)
        
        assert content_emb.shape == (32, 64)
    
    def test_get_embeddings(self, two_tower_model, sample_user_features, sample_content_features):
        """Test embedding extraction methods."""
        # Remove conversion_history from user features for standard model
        user_features = {k: v for k, v in sample_user_features.items() if k != 'conversion_history'}
        
        model = two_tower_model
        model.eval()
        
        with torch.no_grad():
            user_emb = model.get_user_embedding(user_features)
            content_emb = model.get_content_embedding(sample_content_features)
        
        assert user_emb.shape == (32, 64)
        assert content_emb.shape == (32, 64)
    
    def test_save_load(self, two_tower_model, sample_user_features, sample_content_features, tmp_path):
        """Test model saving and loading."""
        # Remove conversion_history from user features for standard model
        user_features = {k: v for k, v in sample_user_features.items() if k != 'conversion_history'}
        
        model = two_tower_model
        model.eval()
        
        # Get original output
        with torch.no_grad():
            original_output = model(user_features, sample_content_features)
        
        # Save model
        save_path = tmp_path / "test_model.pth"
        model.save_model(str(save_path))
        
        # Load model
        loaded_model = TwoTowerModel.load_model(str(save_path))
        loaded_model.eval()
        
        # Compare outputs
        with torch.no_grad():
            loaded_output = loaded_model(user_features, sample_content_features)
        
        torch.testing.assert_close(original_output, loaded_output, rtol=1e-5, atol=1e-5)


class TestConversionTwoTowerModel:
    """Test conversion two-tower model."""
    
    def test_initialization(self, sample_config):
        """Test model initialization."""
        model = ConversionTwoTowerModel(sample_config)
        assert model.embedding_dim == 64
        assert model.user_demographic_dim == 2
        assert model.conversion_history_dim == 16
        assert model.use_focal_loss == True
    
    def test_forward_pass(self, conversion_model, sample_user_features, sample_content_features):
        """Test forward pass."""
        model = conversion_model
        model.eval()
        
        with torch.no_grad():
            output = model(sample_user_features, sample_content_features)
        
        assert output.shape == (32, 1)
        assert torch.all(output >= 0) and torch.all(output <= 1)  # Sigmoid output
    
    def test_forward_conversion(self, conversion_model, sample_user_features, sample_content_features):
        """Test conversion-specific forward pass."""
        model = conversion_model
        model.eval()
        
        with torch.no_grad():
            output = model.forward_conversion(sample_user_features, sample_content_features)
        
        assert output.shape == (32, 1)
        assert torch.all(output >= 0) and torch.all(output <= 1)  # Sigmoid output
    
    def test_focal_loss(self, conversion_model, sample_targets):
        """Test focal loss computation."""
        model = conversion_model
        predictions = torch.rand(32, 1)
        targets = sample_targets
        
        loss = model.focal_loss(predictions, targets)
        assert loss.item() >= 0
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
    
    def test_focal_loss_vs_bce(self, conversion_model, sample_targets):
        """Test focal loss vs binary cross entropy."""
        model = conversion_model
        predictions = torch.rand(32, 1)
        targets = sample_targets
        
        # Test with focal loss
        focal_loss = model.focal_loss(predictions, targets)
        
        # Test with BCE
        model.use_focal_loss = False
        bce_loss = model.focal_loss(predictions, targets)
        
        # Both should be valid losses
        assert focal_loss.item() >= 0
        assert bce_loss.item() >= 0
        assert not torch.isnan(focal_loss)
        assert not torch.isnan(bce_loss)
    
    def test_user_tower_with_conversion_history(self, conversion_model, sample_user_features):
        """Test user tower with conversion history."""
        model = conversion_model
        model.eval()
        
        with torch.no_grad():
            user_emb = model.forward_user_tower(sample_user_features)
        
        assert user_emb.shape == (32, 64)
    
    def test_conversion_head(self, conversion_model, sample_user_features, sample_content_features):
        """Test conversion prediction head."""
        model = conversion_model
        model.eval()
        
        with torch.no_grad():
            user_emb = model.forward_user_tower(sample_user_features)
            content_emb = model.forward_content_tower(sample_content_features)
            
            # Test conversion head directly
            combined_emb = torch.cat([user_emb, content_emb], dim=1)
            conversion_logits = model.conversion_head(combined_emb)
            conversion_probs = torch.sigmoid(conversion_logits)
        
        assert conversion_logits.shape == (32, 1)
        assert conversion_probs.shape == (32, 1)
        assert torch.all(conversion_probs >= 0) and torch.all(conversion_probs <= 1)


class TestModelGradients:
    """Test gradient flow in models."""
    
    def test_gradient_flow_two_tower(self, two_tower_model, sample_user_features, sample_content_features, sample_targets):
        """Test gradient flow in two-tower model."""
        # Remove conversion_history from user features for standard model
        user_features = {k: v for k, v in sample_user_features.items() if k != 'conversion_history'}
        
        model = two_tower_model
        model.train()
        
        # Forward pass
        output = model(user_features, sample_content_features)
        
        # Compute loss
        loss = nn.BCELoss()(torch.sigmoid(output), sample_targets)
        
        # Backward pass
        loss.backward()
        
        # Check gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Gradient is None for {name}"
                assert not torch.all(param.grad == 0), f"Gradient is zero for {name}"
    
    def test_gradient_flow_conversion_model(self, conversion_model, sample_user_features, sample_content_features, sample_targets):
        """Test gradient flow in conversion model."""
        model = conversion_model
        model.train()
        
        # Forward pass
        output = model(sample_user_features, sample_content_features)
        
        # Compute loss
        loss = model.focal_loss(output, sample_targets)
        
        # Backward pass
        loss.backward()
        
        # Check gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Gradient is None for {name}"
                assert not torch.all(param.grad == 0), f"Gradient is zero for {name}"
