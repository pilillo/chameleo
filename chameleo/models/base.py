"""
Base class for two-tower relevance models.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional, List
import torch.nn.functional as F


class BaseTwoTowerModel(nn.Module, ABC):
    """
    Abstract base class for two-tower relevance models.
    
    Two-tower models compute separate embeddings for users and content,
    then compute similarity between these embeddings for relevance prediction.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.embedding_dim = config.get('embedding_dim', 128)
        self.similarity_function = config.get('similarity_function', 'cosine')
        
    @abstractmethod
    def forward_user_tower(self, user_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through the user tower.
        
        Args:
            user_features: Dictionary containing various user features
            
        Returns:
            User embedding tensor of shape (batch_size, embedding_dim)
        """
        pass
    
    @abstractmethod
    def forward_content_tower(self, content_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through the content tower.
        
        Args:
            content_features: Dictionary containing various content features
            
        Returns:
            Content embedding tensor of shape (batch_size, embedding_dim)
        """
        pass
    
    def compute_similarity(self, user_emb: torch.Tensor, content_emb: torch.Tensor) -> torch.Tensor:
        """
        Compute similarity between user and content embeddings.
        
        Args:
            user_emb: User embeddings (batch_size, embedding_dim)
            content_emb: Content embeddings (batch_size, embedding_dim)
            
        Returns:
            Similarity scores (batch_size, 1)
        """
        if self.similarity_function == 'cosine':
            return F.cosine_similarity(user_emb, content_emb, dim=1).unsqueeze(1)
        elif self.similarity_function == 'dot':
            return torch.sum(user_emb * content_emb, dim=1, keepdim=True)
        elif self.similarity_function == 'euclidean':
            dist = torch.norm(user_emb - content_emb, p=2, dim=1, keepdim=True)
            return -dist  # Negative distance for similarity
        elif self.similarity_function == 'mlp':
            # Use MLP to learn similarity function
            combined = torch.cat([user_emb, content_emb], dim=1)
            return self.similarity_mlp(combined)
        else:
            raise ValueError(f"Unknown similarity function: {self.similarity_function}")
    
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
        user_emb = self.forward_user_tower(user_features)
        content_emb = self.forward_content_tower(content_features)
        
        # Normalize embeddings for cosine similarity
        if self.similarity_function == 'cosine':
            user_emb = F.normalize(user_emb, p=2, dim=1)
            content_emb = F.normalize(content_emb, p=2, dim=1)
        
        similarity = self.compute_similarity(user_emb, content_emb)
        return similarity
    
    def get_user_embedding(self, user_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get user embedding for a given user."""
        self.eval()
        with torch.no_grad():
            return self.forward_user_tower(user_features)
    
    def get_content_embedding(self, content_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get content embedding for given content."""
        self.eval()
        with torch.no_grad():
            return self.forward_content_tower(content_features)
    
    def save_model(self, path: str):
        """Save model state dict and config."""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config
        }, path)
    
    @classmethod
    def load_model(cls, path: str):
        """Load model from saved state dict."""
        checkpoint = torch.load(path)
        model = cls(checkpoint['config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        return model
