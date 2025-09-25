"""
Two-tower models with focused feature sets.

User features:
- Demographics: age, gender
- Device info: device_type, screen_width, screen_height
- Location: country (categorical), language (categorical)
- Historical consumption: contents consumed in last month
- Session intent: contents searched/clicked in current session

Content features:
- Type: categorical variable for content types
- Popularity: consumption frequency / total consumption (0.0-1.0)
- Recency: age from publication (0.0-1.0)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
from .base import BaseTwoTowerModel


class TwoTowerModel(BaseTwoTowerModel):
    """
    Two-tower model with focused feature sets.
    
    User tower processes:
    - Demographics (age, gender)
    - Device info (type, screen resolution)
    - Location (country, language) - both categorical
    - Historical consumption (last month)
    - Session intent (current session)
    
    Content tower processes:
    - Content type (categorical)
    - Popularity (0.0-1.0)
    - Recency (0.0-1.0)
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # User tower configuration
        self.user_demographic_dim = config.get('user_demographic_dim', 2)  # age, gender only
        self.device_info_dim = config.get('device_info_dim', 3)
        self.country_dim = config.get('country_dim', 10)  # number of countries
        self.language_dim = config.get('language_dim', 8)  # number of languages
        self.historical_content_dim = config.get('historical_content_dim', 64)
        self.session_intent_dim = config.get('session_intent_dim', 32)
        self.user_tower_hidden_dims = config.get('user_tower_hidden_dims', [256, 128])
        
        # Content tower configuration
        self.content_type_dim = config.get('content_type_dim', 10)
        self.content_feature_dim = config.get('content_feature_dim', 2)  # popularity, recency
        self.content_tower_hidden_dims = config.get('content_tower_hidden_dims', [128, 64])
        
        # Dropout and other hyperparameters
        self.dropout_rate = config.get('dropout_rate', 0.2)
        self.use_batch_norm = config.get('use_batch_norm', True)
        
        # Build user tower
        self._build_user_tower()
        
        # Build content tower
        self._build_content_tower()
        
        # Similarity MLP if using MLP similarity
        if self.similarity_function == 'mlp':
            self.similarity_mlp = nn.Sequential(
                nn.Linear(2 * self.embedding_dim, 128),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(64, 1)
            )
    
    def _build_user_tower(self):
        """Build the user tower architecture."""
        # Input projection layers
        self.user_demographic_proj = nn.Linear(self.user_demographic_dim, 16)
        self.device_info_proj = nn.Linear(self.device_info_dim, 16)
        self.country_proj = nn.Linear(self.country_dim, 16)  # One-hot encoded country
        self.language_proj = nn.Linear(self.language_dim, 16)  # One-hot encoded language
        self.historical_content_proj = nn.Linear(self.historical_content_dim, 64)
        self.session_intent_proj = nn.Linear(self.session_intent_dim, 32)
        
        # Calculate total input dimension
        total_user_dim = 16 + 16 + 16 + 16 + 64 + 32  # Sum of projected dimensions
        
        # Build hidden layers
        user_layers = []
        input_dim = total_user_dim
        
        for hidden_dim in self.user_tower_hidden_dims:
            user_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate)
            ])
            
            if self.use_batch_norm:
                user_layers.append(nn.BatchNorm1d(hidden_dim))
            
            input_dim = hidden_dim
        
        # Output layer
        user_layers.append(nn.Linear(input_dim, self.embedding_dim))
        
        self.user_tower = nn.Sequential(*user_layers)
    
    def _build_content_tower(self):
        """Build the content tower architecture."""
        # Input projection layers
        self.content_type_proj = nn.Linear(self.content_type_dim, 32)
        self.content_feature_proj = nn.Linear(self.content_feature_dim, 16)
        
        # Calculate total input dimension
        total_content_dim = 32 + 16  # Sum of projected dimensions
        
        # Build hidden layers
        content_layers = []
        input_dim = total_content_dim
        
        for hidden_dim in self.content_tower_hidden_dims:
            content_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate)
            ])
            
            if self.use_batch_norm:
                content_layers.append(nn.BatchNorm1d(hidden_dim))
            
            input_dim = hidden_dim
        
        # Output layer
        content_layers.append(nn.Linear(input_dim, self.embedding_dim))
        
        self.content_tower = nn.Sequential(*content_layers)
    
    def forward_user_tower(self, user_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through user tower.
        
        Expected user_features keys:
        - 'demographics': User demographic features (age, gender)
        - 'device_info': Device information (type, screen_width, screen_height)
        - 'country': One-hot encoded country
        - 'language': One-hot encoded language
        - 'historical_content': Historical consumption embeddings
        - 'session_intent': Current session intent embeddings
        """
        # Project different feature types
        demo_proj = F.relu(self.user_demographic_proj(user_features['demographics']))
        device_proj = F.relu(self.device_info_proj(user_features['device_info']))
        country_proj = F.relu(self.country_proj(user_features['country']))
        language_proj = F.relu(self.language_proj(user_features['language']))
        hist_proj = F.relu(self.historical_content_proj(user_features['historical_content']))
        session_proj = F.relu(self.session_intent_proj(user_features['session_intent']))
        
        # Concatenate all user features
        user_input = torch.cat([demo_proj, device_proj, country_proj, language_proj, hist_proj, session_proj], dim=1)
        
        # Pass through user tower
        user_embedding = self.user_tower(user_input)
        
        return user_embedding
    
    def forward_content_tower(self, content_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through content tower.
        
        Expected content_features keys:
        - 'content_type': One-hot encoded content type
        - 'features': Content features (popularity, recency)
        """
        # Project different feature types
        type_proj = F.relu(self.content_type_proj(content_features['content_type']))
        feature_proj = F.relu(self.content_feature_proj(content_features['features']))
        
        # Concatenate all content features
        content_input = torch.cat([type_proj, feature_proj], dim=1)
        
        # Pass through content tower
        content_embedding = self.content_tower(content_input)
        
        return content_embedding


class ConversionTwoTowerModel(TwoTowerModel):
    """
    Conversion-optimized two-tower model.
    
    Extends TwoTowerModel with conversion-specific features:
    - Focal loss for class imbalance
    - Conversion prediction head
    - Historical conversion patterns
    """
    
    def __init__(self, config: Dict[str, Any]):
        # Add conversion-specific configuration
        config.setdefault('conversion_history_dim', 32)
        config.setdefault('use_focal_loss', True)
        config.setdefault('focal_alpha', 0.25)
        config.setdefault('focal_gamma', 2.0)
        
        super().__init__(config)
        
        # Conversion-specific configuration
        self.conversion_history_dim = config.get('conversion_history_dim', 32)
        self.use_focal_loss = config.get('use_focal_loss', True)
        self.focal_alpha = config.get('focal_alpha', 0.25)
        self.focal_gamma = config.get('focal_gamma', 2.0)
        
        # Add conversion history projection
        self.conversion_history_proj = nn.Linear(self.conversion_history_dim, 16)
        
        # Rebuild user tower with conversion history
        self._build_user_tower_with_conversion()
        
        # Build conversion prediction head
        self._build_conversion_head()
    
    def _build_user_tower_with_conversion(self):
        """Build user tower with conversion history."""
        # Input projection layers
        self.user_demographic_proj = nn.Linear(self.user_demographic_dim, 16)
        self.device_info_proj = nn.Linear(self.device_info_dim, 16)
        self.country_proj = nn.Linear(self.country_dim, 16)  # One-hot encoded country
        self.language_proj = nn.Linear(self.language_dim, 16)  # One-hot encoded language
        self.historical_content_proj = nn.Linear(self.historical_content_dim, 64)
        self.session_intent_proj = nn.Linear(self.session_intent_dim, 32)
        self.conversion_history_proj = nn.Linear(self.conversion_history_dim, 32)
        
        # Calculate total input dimension (including conversion history)
        total_user_dim = 16 + 16 + 16 + 16 + 64 + 32 + 32  # Sum of projected dimensions
        
        # Build hidden layers
        user_layers = []
        input_dim = total_user_dim
        
        for hidden_dim in self.user_tower_hidden_dims:
            user_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate)
            ])
            
            if self.use_batch_norm:
                user_layers.append(nn.BatchNorm1d(hidden_dim))
            
            input_dim = hidden_dim
        
        # Output layer
        user_layers.append(nn.Linear(input_dim, self.embedding_dim))
        
        self.user_tower = nn.Sequential(*user_layers)
    
    def _build_conversion_head(self):
        """Build the conversion prediction head."""
        self.conversion_head = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(64, 1)
        )
    
    def forward_user_tower(self, user_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through user tower with conversion history.
        
        Expected user_features keys:
        - 'demographics': User demographic features (age, gender)
        - 'device_info': Device information (type, screen_width, screen_height)
        - 'country': One-hot encoded country
        - 'language': One-hot encoded language
        - 'historical_content': Historical consumption embeddings
        - 'session_intent': Current session intent embeddings
        - 'conversion_history': Historical conversion patterns
        """
        # Project different feature types
        demo_proj = F.relu(self.user_demographic_proj(user_features['demographics']))
        device_proj = F.relu(self.device_info_proj(user_features['device_info']))
        country_proj = F.relu(self.country_proj(user_features['country']))
        language_proj = F.relu(self.language_proj(user_features['language']))
        hist_proj = F.relu(self.historical_content_proj(user_features['historical_content']))
        session_proj = F.relu(self.session_intent_proj(user_features['session_intent']))
        conv_hist_proj = F.relu(self.conversion_history_proj(user_features['conversion_history']))
        
        # Concatenate all user features
        user_input = torch.cat([demo_proj, device_proj, country_proj, language_proj, hist_proj, session_proj, conv_hist_proj], dim=1)
        
        # Pass through user tower
        user_embedding = self.user_tower(user_input)
        
        return user_embedding
    
    def forward_conversion(self, user_features: Dict[str, torch.Tensor], 
                          content_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass specifically for conversion prediction.
        
        Args:
            user_features: Dictionary of user features
            content_features: Dictionary of content features
            
        Returns:
            Conversion probability (batch_size, 1)
        """
        user_emb = self.forward_user_tower(user_features)
        content_emb = self.forward_content_tower(content_features)
        
        # Normalize embeddings for cosine similarity
        if self.similarity_function == 'cosine':
            user_emb = F.normalize(user_emb, p=2, dim=1)
            content_emb = F.normalize(content_emb, p=2, dim=1)
        
        # Compute similarity
        similarity = self.compute_similarity(user_emb, content_emb)
        
        # Use conversion head for final prediction
        combined_emb = torch.cat([user_emb, content_emb], dim=1)
        conversion_logits = self.conversion_head(combined_emb)
        
        return torch.sigmoid(conversion_logits)
    
    def focal_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss for handling class imbalance in conversion prediction.
        
        Args:
            predictions: Predicted conversion probabilities (batch_size, 1)
            targets: Ground truth conversion labels (batch_size, 1)
            
        Returns:
            Focal loss value
        """
        if not self.use_focal_loss:
            return F.binary_cross_entropy(predictions, targets)
        
        # Compute focal loss
        ce_loss = F.binary_cross_entropy(predictions, targets, reduction='none')
        p_t = predictions * targets + (1 - predictions) * (1 - targets)
        alpha_t = self.focal_alpha * targets + (1 - self.focal_alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - p_t) ** self.focal_gamma
        
        return (focal_weight * ce_loss).mean()
    
    def forward(self, user_features: Dict[str, torch.Tensor], 
                content_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through both towers.
        
        Args:
            user_features: Dictionary of user features
            content_features: Dictionary of content features
            
        Returns:
            Relevance scores (batch_size, 1)
        """
        return self.forward_conversion(user_features, content_features)
