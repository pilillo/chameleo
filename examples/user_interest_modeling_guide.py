"""
User Interest Modeling Guide for Two-Tower Architecture

This guide demonstrates different approaches to model user interests:
1. Historical interests (long-term patterns)
2. Session interests (short-term intent)
3. Advanced techniques for interest modeling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chameleo.models import TwoTowerModel, ConversionTwoTowerModel


class UserInterestModeler:
    """
    Advanced user interest modeling with multiple techniques.
    
    This class provides various methods to model user interests:
    - Historical consumption patterns
    - Current session intent
    - Temporal dynamics
    - Interest evolution
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.historical_dim = config.get('historical_content_dim', 64)
        self.session_dim = config.get('session_intent_dim', 32)
        self.embedding_dim = config.get('embedding_dim', 128)
        
    def method_1_simple_averaging(self, historical_items: List[Dict], session_items: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Method 1: Simple averaging of historical and session items.
        
        This is the simplest approach - just average the embeddings of consumed items.
        
        Args:
            historical_items: List of historical consumption items with embeddings
            session_items: List of current session items with embeddings
            
        Returns:
            Tuple of (historical_embedding, session_embedding)
        """
        # Historical interests - simple average
        if historical_items:
            hist_embeddings = np.array([item['embedding'] for item in historical_items])
            historical_embedding = np.mean(hist_embeddings, axis=0)
        else:
            historical_embedding = np.zeros(self.historical_dim)
        
        # Session interests - simple average
        if session_items:
            session_embeddings = np.array([item['embedding'] for item in session_items])
            session_embedding = np.mean(session_embeddings, axis=0)
        else:
            session_embedding = np.zeros(self.session_dim)
        
        return historical_embedding, session_embedding
    
    def method_2_weighted_averaging(self, historical_items: List[Dict], session_items: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Method 2: Weighted averaging based on recency and engagement.
        
        More recent and highly engaged items get higher weights.
        
        Args:
            historical_items: List with 'embedding', 'timestamp', 'engagement_score'
            session_items: List with 'embedding', 'timestamp', 'engagement_score'
            
        Returns:
            Tuple of (historical_embedding, session_embedding)
        """
        # Historical interests - weighted by recency and engagement
        if historical_items:
            hist_embeddings = np.array([item['embedding'] for item in historical_items])
            
            # Calculate weights based on recency and engagement
            weights = []
            current_time = datetime.now()
            
            for item in historical_items:
                # Recency weight (exponential decay)
                days_ago = (current_time - item['timestamp']).days
                recency_weight = np.exp(-days_ago / 30)  # 30-day half-life
                
                # Engagement weight
                engagement_weight = item.get('engagement_score', 1.0)
                
                # Combined weight
                weight = recency_weight * engagement_weight
                weights.append(weight)
            
            weights = np.array(weights)
            weights = weights / (np.sum(weights) + 1e-8)  # Normalize
            
            historical_embedding = np.average(hist_embeddings, axis=0, weights=weights)
        else:
            historical_embedding = np.zeros(self.historical_dim)
        
        # Session interests - weighted by recency and engagement
        if session_items:
            session_embeddings = np.array([item['embedding'] for item in session_items])
            
            # Calculate weights (session items are more recent, so higher recency weight)
            weights = []
            current_time = datetime.now()
            
            for item in session_items:
                # Recency weight (stronger for session items)
                minutes_ago = (current_time - item['timestamp']).total_seconds() / 60
                recency_weight = np.exp(-minutes_ago / 60)  # 1-hour half-life
                
                # Engagement weight
                engagement_weight = item.get('engagement_score', 1.0)
                
                # Combined weight
                weight = recency_weight * engagement_weight
                weights.append(weight)
            
            weights = np.array(weights)
            weights = weights / (np.sum(weights) + 1e-8)  # Normalize
            
            session_embedding = np.average(session_embeddings, axis=0, weights=weights)
        else:
            session_embedding = np.zeros(self.session_dim)
        
        return historical_embedding, session_embedding
    
    def method_3_attention_mechanism(self, historical_items: List[Dict], session_items: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Method 3: Attention mechanism to focus on relevant items.
        
        Uses attention to dynamically weight different items based on context.
        
        Args:
            historical_items: List with 'embedding', 'content_type', 'timestamp'
            session_items: List with 'embedding', 'content_type', 'timestamp'
            
        Returns:
            Tuple of (historical_embedding, session_embedding)
        """
        # Historical interests - attention mechanism
        if historical_items:
            hist_embeddings = torch.FloatTensor([item['embedding'] for item in historical_items])
            hist_types = torch.LongTensor([item['content_type'] for item in historical_items])
            
            # Simple attention based on content type diversity
            # Items with more diverse content types get higher attention
            type_diversity = torch.zeros(len(historical_items))
            for i, item_type in enumerate(hist_types):
                # Count how many different types this item represents
                diversity = len(set(hist_types.tolist())) / len(historical_items)
                type_diversity[i] = diversity
            
            # Attention weights
            attention_weights = F.softmax(type_diversity, dim=0)
            
            # Weighted sum
            historical_embedding = torch.sum(hist_embeddings * attention_weights.unsqueeze(1), dim=0)
            historical_embedding = historical_embedding.numpy()
        else:
            historical_embedding = np.zeros(self.historical_dim)
        
        # Session interests - attention mechanism
        if session_items:
            session_embeddings = torch.FloatTensor([item['embedding'] for item in session_items])
            session_types = torch.LongTensor([item['content_type'] for item in session_items])
            
            # Attention based on recency and type diversity
            current_time = datetime.now()
            recency_scores = []
            
            for item in session_items:
                minutes_ago = (current_time - item['timestamp']).total_seconds() / 60
                recency_score = np.exp(-minutes_ago / 30)  # 30-minute half-life
                recency_scores.append(recency_score)
            
            recency_scores = torch.FloatTensor(recency_scores)
            attention_weights = F.softmax(recency_scores, dim=0)
            
            # Weighted sum
            session_embedding = torch.sum(session_embeddings * attention_weights.unsqueeze(1), dim=0)
            session_embedding = session_embedding.numpy()
        else:
            session_embedding = np.zeros(self.session_dim)
        
        return historical_embedding, session_embedding
    
    def method_4_sequential_modeling(self, historical_items: List[Dict], session_items: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Method 4: Sequential modeling using RNN/LSTM.
        
        Models the sequence of user interactions to capture temporal patterns.
        
        Args:
            historical_items: List with 'embedding', 'timestamp' (sorted by time)
            session_items: List with 'embedding', 'timestamp' (sorted by time)
            
        Returns:
            Tuple of (historical_embedding, session_embedding)
        """
        # Historical interests - LSTM
        if historical_items and len(historical_items) > 1:
            hist_embeddings = torch.FloatTensor([item['embedding'] for item in historical_items])
            
            # LSTM for historical sequence
            lstm = nn.LSTM(self.historical_dim, self.historical_dim, batch_first=True)
            hist_output, (hist_hidden, hist_cell) = lstm(hist_embeddings.unsqueeze(0))
            
            # Use the last hidden state
            historical_embedding = hist_hidden[-1].squeeze().detach().numpy()
        else:
            historical_embedding = np.zeros(self.historical_dim)
        
        # Session interests - LSTM
        if session_items and len(session_items) > 1:
            session_embeddings = torch.FloatTensor([item['embedding'] for item in session_items])
            
            # LSTM for session sequence
            lstm = nn.LSTM(self.session_dim, self.session_dim, batch_first=True)
            session_output, (session_hidden, session_cell) = lstm(session_embeddings.unsqueeze(0))
            
            # Use the last hidden state
            session_embedding = session_hidden[-1].squeeze().detach().numpy()
        else:
            session_embedding = np.zeros(self.session_dim)
        
        return historical_embedding, session_embedding
    
    def method_5_interest_evolution(self, historical_items: List[Dict], session_items: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Method 5: Interest evolution modeling.
        
        Models how user interests change over time and predicts current interests.
        
        Args:
            historical_items: List with 'embedding', 'timestamp', 'content_type'
            session_items: List with 'embedding', 'timestamp', 'content_type'
            
        Returns:
            Tuple of (historical_embedding, session_embedding)
        """
        # Historical interests - interest evolution
        if historical_items:
            # Group by time periods (e.g., weekly)
            current_time = datetime.now()
            weekly_groups = {}
            
            for item in historical_items:
                weeks_ago = (current_time - item['timestamp']).days // 7
                if weeks_ago not in weekly_groups:
                    weekly_groups[weeks_ago] = []
                weekly_groups[weeks_ago].append(item)
            
            # Calculate interest evolution
            if len(weekly_groups) > 1:
                # Get embeddings for each week
                weekly_embeddings = []
                for week in sorted(weekly_groups.keys()):
                    week_items = weekly_groups[week]
                    week_embedding = np.mean([item['embedding'] for item in week_items], axis=0)
                    weekly_embeddings.append(week_embedding)
                
                # Calculate trend (linear regression on weekly embeddings)
                weekly_embeddings = np.array(weekly_embeddings)
                weeks = np.array(sorted(weekly_groups.keys())).reshape(-1, 1)
                
                # Simple linear trend
                trend = np.polyfit(weeks.flatten(), weekly_embeddings.mean(axis=1), 1)[0]
                
                # Predict current interest
                current_week = 0
                historical_embedding = weekly_embeddings[-1] + trend * (current_week - weeks[-1][0])
            else:
                # Not enough data for trend, use simple average
                historical_embedding = np.mean([item['embedding'] for item in historical_items], axis=0)
        else:
            historical_embedding = np.zeros(self.historical_dim)
        
        # Session interests - current intent
        if session_items:
            # Session items represent current intent
            session_embeddings = np.array([item['embedding'] for item in session_items])
            
            # Weight by recency within session
            current_time = datetime.now()
            weights = []
            for item in session_items:
                minutes_ago = (current_time - item['timestamp']).total_seconds() / 60
                weight = np.exp(-minutes_ago / 15)  # 15-minute half-life
                weights.append(weight)
            
            weights = np.array(weights)
            weights = weights / (np.sum(weights) + 1e-8)
            
            session_embedding = np.average(session_embeddings, axis=0, weights=weights)
        else:
            session_embedding = np.zeros(self.session_dim)
        
        return historical_embedding, session_embedding


def create_sample_data():
    """Create sample data for demonstration."""
    # Sample historical items
    historical_items = []
    for i in range(20):
        historical_items.append({
            'embedding': np.random.randn(64),
            'content_type': np.random.randint(0, 10),
            'timestamp': datetime.now() - timedelta(days=np.random.randint(1, 30)),
            'engagement_score': np.random.uniform(0.5, 1.0)
        })
    
    # Sample session items
    session_items = []
    for i in range(5):
        session_items.append({
            'embedding': np.random.randn(32),
            'content_type': np.random.randint(0, 10),
            'timestamp': datetime.now() - timedelta(minutes=np.random.randint(1, 60)),
            'engagement_score': np.random.uniform(0.7, 1.0)
        })
    
    return historical_items, session_items


def demonstrate_interest_modeling():
    """Demonstrate different interest modeling methods."""
    print("User Interest Modeling Guide")
    print("=" * 50)
    
    # Configuration
    config = {
        'historical_content_dim': 64,
        'session_intent_dim': 32,
        'embedding_dim': 128
    }
    
    # Create modeler
    modeler = UserInterestModeler(config)
    
    # Create sample data
    historical_items, session_items = create_sample_data()
    
    print(f"Sample data:")
    print(f"  Historical items: {len(historical_items)}")
    print(f"  Session items: {len(session_items)}")
    print()
    
    # Method 1: Simple averaging
    print("Method 1: Simple Averaging")
    print("-" * 30)
    hist_emb_1, session_emb_1 = modeler.method_1_simple_averaging(historical_items, session_items)
    print(f"Historical embedding shape: {hist_emb_1.shape}")
    print(f"Session embedding shape: {session_emb_1.shape}")
    print(f"Historical embedding norm: {np.linalg.norm(hist_emb_1):.3f}")
    print(f"Session embedding norm: {np.linalg.norm(session_emb_1):.3f}")
    print()
    
    # Method 2: Weighted averaging
    print("Method 2: Weighted Averaging")
    print("-" * 30)
    hist_emb_2, session_emb_2 = modeler.method_2_weighted_averaging(historical_items, session_items)
    print(f"Historical embedding shape: {hist_emb_2.shape}")
    print(f"Session embedding shape: {session_emb_2.shape}")
    print(f"Historical embedding norm: {np.linalg.norm(hist_emb_2):.3f}")
    print(f"Session embedding norm: {np.linalg.norm(session_emb_2):.3f}")
    print()
    
    # Method 3: Attention mechanism
    print("Method 3: Attention Mechanism")
    print("-" * 30)
    hist_emb_3, session_emb_3 = modeler.method_3_attention_mechanism(historical_items, session_items)
    print(f"Historical embedding shape: {hist_emb_3.shape}")
    print(f"Session embedding shape: {session_emb_3.shape}")
    print(f"Historical embedding norm: {np.linalg.norm(hist_emb_3):.3f}")
    print(f"Session embedding norm: {np.linalg.norm(session_emb_3):.3f}")
    print()
    
    # Method 4: Sequential modeling
    print("Method 4: Sequential Modeling (LSTM)")
    print("-" * 30)
    hist_emb_4, session_emb_4 = modeler.method_4_sequential_modeling(historical_items, session_items)
    print(f"Historical embedding shape: {hist_emb_4.shape}")
    print(f"Session embedding shape: {session_emb_4.shape}")
    print(f"Historical embedding norm: {np.linalg.norm(hist_emb_4):.3f}")
    print(f"Session embedding norm: {np.linalg.norm(session_emb_4):.3f}")
    print()
    
    # Method 5: Interest evolution
    print("Method 5: Interest Evolution")
    print("-" * 30)
    hist_emb_5, session_emb_5 = modeler.method_5_interest_evolution(historical_items, session_items)
    print(f"Historical embedding shape: {hist_emb_5.shape}")
    print(f"Session embedding shape: {session_emb_5.shape}")
    print(f"Historical embedding norm: {np.linalg.norm(hist_emb_5):.3f}")
    print(f"Session embedding norm: {np.linalg.norm(session_emb_5):.3f}")
    print()
    
    # Compare methods
    print("Method Comparison")
    print("-" * 30)
    methods = [
        ("Simple Averaging", hist_emb_1, session_emb_1),
        ("Weighted Averaging", hist_emb_2, session_emb_2),
        ("Attention Mechanism", hist_emb_3, session_emb_3),
        ("Sequential Modeling", hist_emb_4, session_emb_4),
        ("Interest Evolution", hist_emb_5, session_emb_5)
    ]
    
    print("Historical embedding similarities:")
    for i, (name1, emb1, _) in enumerate(methods):
        for j, (name2, emb2, _) in enumerate(methods[i+1:], i+1):
            similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            print(f"  {name1} vs {name2}: {similarity:.3f}")
    
    print("\nSession embedding similarities:")
    for i, (name1, _, emb1) in enumerate(methods):
        for j, (name2, _, emb2) in enumerate(methods[i+1:], i+1):
            similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            print(f"  {name1} vs {name2}: {similarity:.3f}")


def practical_usage_example():
    """Show how to use interest modeling in practice."""
    print("\n" + "=" * 50)
    print("Practical Usage Example")
    print("=" * 50)
    
    # Configuration for simplified two-tower model
    config = {
        'embedding_dim': 128,
        'user_demographic_dim': 2,
        'device_info_dim': 3,
        'country_dim': 10,
        'language_dim': 8,
        'historical_content_dim': 64,
        'session_intent_dim': 32,
        'conversion_history_dim': 32,
        'content_type_dim': 10,
        'content_feature_dim': 2,
        'user_tower_hidden_dims': [256, 128],
        'content_tower_hidden_dims': [128, 64],
        'dropout_rate': 0.2,
        'similarity_function': 'cosine',
        'use_focal_loss': True,
        'focal_alpha': 0.25,
        'focal_gamma': 2.0
    }
    
    # Create model
    model = ConversionTwoTowerModel(config)
    
    # Create sample user data
    user_data = {
        'age': 28,
        'gender': 1,
        'device_type': 0,  # mobile
        'screen_width': 375,
        'screen_height': 667,
        'country': 'US',
        'language': 'en'
    }
    
    # Create sample historical and session data
    historical_items = [
        {'embedding': np.random.randn(64), 'timestamp': datetime.now() - timedelta(days=7)},
        {'embedding': np.random.randn(64), 'timestamp': datetime.now() - timedelta(days=3)},
        {'embedding': np.random.randn(64), 'timestamp': datetime.now() - timedelta(days=1)}
    ]
    
    session_items = [
        {'embedding': np.random.randn(32), 'timestamp': datetime.now() - timedelta(minutes=30)},
        {'embedding': np.random.randn(32), 'timestamp': datetime.now() - timedelta(minutes=10)}
    ]
    
    # Model interests using weighted averaging
    modeler = UserInterestModeler(config)
    historical_embedding, session_embedding = modeler.method_2_weighted_averaging(
        historical_items, session_items
    )
    
    # Prepare user features
    user_features = {
        'demographics': np.array([user_data['age'] / 100, user_data['gender']]),
        'device_info': np.array([user_data['device_type'], user_data['screen_width'] / 2000, user_data['screen_height'] / 2000]),
        'country': np.zeros(10),  # One-hot encoded country
        'language': np.zeros(8),  # One-hot encoded language
        'historical_content': historical_embedding,
        'session_intent': session_embedding,
        'conversion_history': np.random.randn(32)
    }
    
    # Set country and language
    user_features['country'][0] = 1.0  # US
    user_features['language'][0] = 1.0  # English
    
    # Create sample content
    content_features = {
        'content_type': np.zeros(10),
        'features': np.array([0.8, 0.9])  # popularity, recency
    }
    content_features['content_type'][2] = 1.0  # Content type 2
    
    # Convert to tensors
    user_features = {k: torch.FloatTensor(v).unsqueeze(0) for k, v in user_features.items()}
    content_features = {k: torch.FloatTensor(v).unsqueeze(0) for k, v in content_features.items()}
    
    # Make prediction
    model.eval()
    with torch.no_grad():
        conversion_prob = model(user_features, content_features)
        user_emb = model.get_user_embedding(user_features)
        content_emb = model.get_content_embedding(content_features)
    
    print(f"Conversion probability: {conversion_prob.item():.3f}")
    print(f"User embedding shape: {user_emb.shape}")
    print(f"Content embedding shape: {content_emb.shape}")
    print(f"User embedding norm: {torch.norm(user_emb).item():.3f}")
    print(f"Content embedding norm: {torch.norm(content_emb).item():.3f}")
    
    # Show how different interest modeling affects predictions
    print("\nComparing different interest modeling methods:")
    
    methods = [
        ("Simple Averaging", modeler.method_1_simple_averaging),
        ("Weighted Averaging", modeler.method_2_weighted_averaging),
        ("Attention Mechanism", modeler.method_3_attention_mechanism)
    ]
    
    for method_name, method_func in methods:
        hist_emb, session_emb = method_func(historical_items, session_items)
        
        # Update user features
        user_features['historical_content'] = torch.FloatTensor(hist_emb).unsqueeze(0)
        user_features['session_intent'] = torch.FloatTensor(session_emb).unsqueeze(0)
        
        # Make prediction
        with torch.no_grad():
            prob = model(user_features, content_features)
        
        print(f"  {method_name}: {prob.item():.3f}")


if __name__ == "__main__":
    demonstrate_interest_modeling()
    practical_usage_example()
