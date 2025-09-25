"""
Pytest configuration and fixtures for Chameleo tests.
"""

import pytest
import torch
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chameleo.models import TwoTowerModel, ConversionTwoTowerModel
from chameleo.conversion import ConversionDataGenerator


@pytest.fixture
def device():
    """Get device for testing."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def sample_config():
    """Sample configuration for models."""
    return {
        'embedding_dim': 64,
        'user_demographic_dim': 2,  # age, gender
        'device_info_dim': 3,       # device type, screen width, height
        'country_dim': 10,          # number of countries
        'language_dim': 8,          # number of languages
        'historical_content_dim': 32,
        'session_intent_dim': 16,
        'conversion_history_dim': 16,
        'content_type_dim': 10,
        'content_feature_dim': 2,   # popularity, recency
        'user_tower_hidden_dims': [128, 64],
        'content_tower_hidden_dims': [128, 64],
        'dropout_rate': 0.1,
        'similarity_function': 'cosine'
    }


@pytest.fixture
def sample_user_features():
    """Sample user features for testing."""
    batch_size = 32
    return {
        'demographics': torch.randn(batch_size, 2),      # age, gender
        'device_info': torch.randn(batch_size, 3),       # device type, screen width, height
        'country': torch.randn(batch_size, 10),          # one-hot encoded country
        'language': torch.randn(batch_size, 8),          # one-hot encoded language
        'historical_content': torch.randn(batch_size, 32),
        'session_intent': torch.randn(batch_size, 16),
        'conversion_history': torch.randn(batch_size, 16)
    }


@pytest.fixture
def sample_content_features():
    """Sample content features for testing."""
    batch_size = 32
    return {
        'content_type': torch.randn(batch_size, 10),     # one-hot encoded content type
        'features': torch.randn(batch_size, 2)           # popularity, recency
    }


@pytest.fixture
def sample_targets():
    """Sample targets for testing."""
    batch_size = 32
    return torch.randint(0, 2, (batch_size, 1)).float()


@pytest.fixture
def small_data_generator():
    """Small data generator for testing."""
    config = {
        'n_users': 100,
        'n_contents': 50,
        'n_impressions': 1000,
        'conversion_rate': 0.1,
        'random_seed': 42
    }
    return ConversionDataGenerator(config)


@pytest.fixture
def sample_data(small_data_generator):
    """Generate sample data for testing."""
    return small_data_generator.generate_complete_dataset()


@pytest.fixture
def two_tower_model(sample_config):
    """Create a two-tower model for testing."""
    return TwoTowerModel(sample_config)


@pytest.fixture
def conversion_model(sample_config):
    """Create a conversion two-tower model for testing."""
    return ConversionTwoTowerModel(sample_config)


@pytest.fixture
def sample_batch(sample_user_features, sample_content_features, sample_targets):
    """Create a sample batch for testing."""
    return sample_user_features, sample_content_features, sample_targets
