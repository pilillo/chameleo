"""
Data processing utilities for two-tower models.
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Any, Tuple, Optional
import pandas as pd
from collections import defaultdict


class TwoTowerDataset(Dataset):
    """
    Dataset class for two-tower models.
    
    Handles the complex feature structure required for two-tower architectures.
    """
    
    def __init__(self, 
                 user_features: Dict[str, np.ndarray],
                 content_features: Dict[str, np.ndarray], 
                 relevance_scores: np.ndarray,
                 user_ids: Optional[np.ndarray] = None,
                 content_ids: Optional[np.ndarray] = None):
        """
        Initialize dataset.
        
        Args:
            user_features: Dictionary of user feature arrays
            content_features: Dictionary of content feature arrays
            relevance_scores: Array of relevance scores
            user_ids: Optional user IDs for tracking
            content_ids: Optional content IDs for tracking
        """
        self.user_features = user_features
        self.content_features = content_features
        self.relevance_scores = relevance_scores
        self.user_ids = user_ids
        self.content_ids = content_ids
        
        self.n_samples = len(relevance_scores)
        
        # Validate data consistency
        for key, features in user_features.items():
            assert len(features) == self.n_samples, f"User feature {key} length mismatch"
        
        for key, features in content_features.items():
            assert len(features) == self.n_samples, f"Content feature {key} length mismatch"
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        """Get a single sample."""
        user_sample = {key: torch.FloatTensor(features[idx]) for key, features in self.user_features.items()}
        content_sample = {key: torch.FloatTensor(features[idx]) for key, features in self.content_features.items()}
        
        sample = {
            'user_features': user_sample,
            'content_features': content_sample,
            'relevance_score': torch.FloatTensor([self.relevance_scores[idx]])
        }
        
        if self.user_ids is not None:
            sample['user_id'] = self.user_ids[idx]
        if self.content_ids is not None:
            sample['content_id'] = self.content_ids[idx]
        
        return sample


class TwoTowerDataProcessor:
    """
    Data processor for preparing two-tower model inputs.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.user_feature_config = config.get('user_features', {})
        self.content_feature_config = config.get('content_features', {})
        
    def process_interactions(self, 
                           interactions_df: pd.DataFrame,
                           user_features_df: pd.DataFrame,
                           content_features_df: pd.DataFrame) -> Tuple[TwoTowerDataset, TwoTowerDataset, TwoTowerDataset]:
        """
        Process interaction data into train/val/test datasets.
        
        Args:
            interactions_df: DataFrame with columns [user_id, content_id, relevance_score, timestamp]
            user_features_df: DataFrame with user features
            content_features_df: DataFrame with content features
            
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        # Merge features
        merged_df = interactions_df.merge(user_features_df, on='user_id', how='left')
        merged_df = merged_df.merge(content_features_df, on='content_id', how='left')
        
        # Sort by timestamp for temporal splits
        merged_df = merged_df.sort_values('timestamp')
        
        # Split data temporally
        n_total = len(merged_df)
        train_size = int(0.7 * n_total)
        val_size = int(0.15 * n_total)
        
        train_df = merged_df[:train_size]
        val_df = merged_df[train_size:train_size + val_size]
        test_df = merged_df[train_size + val_size:]
        
        # Process each split
        train_dataset = self._create_dataset(train_df)
        val_dataset = self._create_dataset(val_df)
        test_dataset = self._create_dataset(test_df)
        
        return train_dataset, val_dataset, test_dataset
    
    def _create_dataset(self, df: pd.DataFrame) -> TwoTowerDataset:
        """Create dataset from DataFrame."""
        
        # Process user features
        user_features = self._process_user_features(df)
        
        # Process content features  
        content_features = self._process_content_features(df)
        
        # Extract relevance scores
        relevance_scores = df['relevance_score'].values
        
        # Extract IDs
        user_ids = df['user_id'].values if 'user_id' in df.columns else None
        content_ids = df['content_id'].values if 'content_id' in df.columns else None
        
        return TwoTowerDataset(
            user_features=user_features,
            content_features=content_features,
            relevance_scores=relevance_scores,
            user_ids=user_ids,
            content_ids=content_ids
        )
    
    def _process_user_features(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Process user features for the user tower."""
        user_features = {}
        
        # Demographics
        if 'demographics' in self.user_feature_config:
            demo_cols = self.user_feature_config['demographics']
            user_features['demographics'] = df[demo_cols].values.astype(np.float32)
        
        # Context features
        if 'context' in self.user_feature_config:
            context_cols = self.user_feature_config['context']
            user_features['context'] = df[context_cols].values.astype(np.float32)
        
        # Historical content embeddings (simplified - in practice, you'd compute these)
        if 'historical_content' in self.user_feature_config:
            hist_dim = self.user_feature_config['historical_content']['embedding_dim']
            max_items = self.user_feature_config['historical_content'].get('max_items', 50)
            
            # For now, create random historical embeddings
            # In practice, you'd compute these from actual historical interactions
            batch_size = len(df)
            user_features['historical_content'] = np.random.randn(
                batch_size, hist_dim
            ).astype(np.float32)
        
        return user_features
    
    def _process_content_features(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Process content features for the content tower."""
        content_features = {}
        
        # Content features
        if 'features' in self.content_feature_config:
            feature_cols = self.content_feature_config['features']
            content_features['features'] = df[feature_cols].values.astype(np.float32)
        
        # Content metadata
        if 'metadata' in self.content_feature_config:
            metadata_cols = self.content_feature_config['metadata']
            content_features['metadata'] = df[metadata_cols].values.astype(np.float32)
        
        return content_features


def create_data_loaders(train_dataset: TwoTowerDataset,
                       val_dataset: TwoTowerDataset,
                       test_dataset: TwoTowerDataset,
                       batch_size: int = 128,
                       num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create data loaders for training and evaluation."""
    
    def collate_fn(batch):
        """Custom collate function for two-tower data."""
        user_features = {}
        content_features = {}
        relevance_scores = []
        
        for sample in batch:
            # Collect user features
            for key, value in sample['user_features'].items():
                if key not in user_features:
                    user_features[key] = []
                user_features[key].append(value)
            
            # Collect content features
            for key, value in sample['content_features'].items():
                if key not in content_features:
                    content_features[key] = []
                content_features[key].append(value)
            
            relevance_scores.append(sample['relevance_score'])
        
        # Stack tensors
        for key in user_features:
            user_features[key] = torch.stack(user_features[key])
        
        for key in content_features:
            content_features[key] = torch.stack(content_features[key])
        
        relevance_scores = torch.stack(relevance_scores)
        
        return user_features, content_features, relevance_scores
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn
    )
    
    return train_loader, val_loader, test_loader
