"""
Simplified data generator for conversion and impression events.

This generator creates realistic user behavior patterns with simplified features:
- User: device info, country, language, demographics, historical consumption, session intent
- Content: type, popularity, recency
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import torch
from datetime import datetime, timedelta
import random


class SimplifiedConversionDataGenerator:
    """
    Generate synthetic conversion and impression data with simplified features.
    
    User features:
    - Device info: mobile/web, screen resolution
    - Location: country, language
    - Demographics: basic info
    - Historical consumption: contents consumed in last month
    - Session intent: contents searched/clicked in current session
    
    Content features:
    - Type: categorical variable for content types
    - Popularity: consumption frequency / total consumption (0.0-1.0)
    - Recency: age from publication (0.0-1.0, where 1.0 is most recent)
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.n_users = config.get('n_users', 10000)
        self.n_contents = config.get('n_contents', 5000)
        self.n_impressions = config.get('n_impressions', 100000)
        self.conversion_rate = config.get('conversion_rate', 0.05)
        
        # Feature dimensions
        self.user_demographic_dim = config.get('user_demographic_dim', 2)  # age, gender only
        self.device_info_dim = config.get('device_info_dim', 3)  # device_type, screen_width, screen_height
        self.country_dim = config.get('country_dim', 10)  # number of countries
        self.language_dim = config.get('language_dim', 8)  # number of languages
        self.historical_content_dim = config.get('historical_content_dim', 64)  # embedding dimension
        self.session_intent_dim = config.get('session_intent_dim', 32)  # embedding dimension
        self.max_historical_items = config.get('max_historical_items', 50)
        self.max_session_items = config.get('max_session_items', 10)
        
        # Content features
        self.content_type_dim = config.get('content_type_dim', 10)  # number of content types
        self.content_feature_dim = config.get('content_feature_dim', 2)  # popularity, recency
        
        # Random seed for reproducibility
        self.random_seed = config.get('random_seed', 42)
        np.random.seed(self.random_seed)
        random.seed(self.random_seed)
    
    def generate_user_data(self) -> pd.DataFrame:
        """Generate user data with simplified features."""
        users = []
        
        # Set random seed for reproducibility
        np.random.seed(self.random_seed)
        random.seed(self.random_seed)
        
        # Device types and screen resolutions
        device_configs = [
            {'type': 'mobile', 'width': 375, 'height': 667},  # iPhone SE
            {'type': 'mobile', 'width': 414, 'height': 896},  # iPhone 11
            {'type': 'mobile', 'width': 360, 'height': 640},  # Android
            {'type': 'web', 'width': 1920, 'height': 1080},   # Desktop
            {'type': 'web', 'width': 1366, 'height': 768},    # Laptop
            {'type': 'web', 'width': 1440, 'height': 900},    # MacBook
        ]
        
        # Countries and languages
        countries = ['US', 'UK', 'CA', 'AU', 'DE', 'FR', 'ES', 'IT', 'BR', 'MX']
        languages = ['en', 'es', 'fr', 'de', 'it', 'pt', 'nl', 'sv', 'no', 'da']
        
        for user_id in range(self.n_users):
            # Basic demographics
            age = np.random.normal(35, 15)
            age = max(18, min(80, age))
            
            gender = np.random.choice([0, 1])  # 0: female, 1: male
            
            # Device info
            device_config = np.random.choice(device_configs)
            device_type = 1 if device_config['type'] == 'web' else 0  # 0: mobile, 1: web
            screen_width = device_config['width']
            screen_height = device_config['height']
            
            # Location
            country = np.random.choice(countries)
            language = np.random.choice(languages)
            
            # User preferences (latent factors)
            content_type_preference = np.random.dirichlet([1] * self.content_type_dim)
            recency_preference = np.random.beta(2, 3)  # Most users prefer recent content
            popularity_preference = np.random.beta(3, 2)  # Slight bias toward popular content
            
            users.append({
                'user_id': user_id,
                'age': age,
                'gender': gender,
                'device_type': device_type,
                'screen_width': screen_width,
                'screen_height': screen_height,
                'country': country,
                'language': language,
                'content_type_preference': content_type_preference,
                'recency_preference': recency_preference,
                'popularity_preference': popularity_preference
            })
        
        return pd.DataFrame(users)
    
    def generate_content_data(self) -> pd.DataFrame:
        """Generate content data with simplified features."""
        contents = []
        
        # Content types
        content_types = [
            'video', 'article', 'product', 'course', 'podcast',
            'book', 'music', 'game', 'app', 'event'
        ]
        
        for content_id in range(self.n_contents):
            # Content type
            content_type = np.random.choice(len(content_types))
            
            # Popularity: consumption frequency / total consumption (0.0-1.0)
            # Use beta distribution to create realistic popularity distribution
            popularity = np.random.beta(1, 9)  # Most contents are not very popular
            
            # Recency: age from publication (0.0-1.0, where 1.0 is most recent)
            # Use beta distribution to create realistic recency distribution
            recency = np.random.beta(2, 3)  # Most contents are somewhat recent
            
            # Additional content attributes
            quality_score = np.random.beta(3, 2)  # Quality score (0-1)
            engagement_score = np.random.beta(2, 3)  # Engagement score (0-1)
            
            contents.append({
                'content_id': content_id,
                'content_type': content_type,
                'popularity': popularity,
                'recency': recency,
                'quality_score': quality_score,
                'engagement_score': engagement_score,
                'created_at': datetime.now() - timedelta(days=np.random.randint(0, 365))
            })
        
        return pd.DataFrame(contents)
    
    def generate_impressions(self, users_df: pd.DataFrame, contents_df: pd.DataFrame) -> pd.DataFrame:
        """Generate impression events."""
        impressions = []
        
        # Generate temporal patterns
        start_date = datetime(2023, 1, 1)
        end_date = datetime(2023, 12, 31)
        date_range = (end_date - start_date).days
        
        for _ in range(self.n_impressions):
            # Select user and content
            user_id = np.random.randint(0, self.n_users)
            content_id = np.random.randint(0, self.n_contents)
            
            user = users_df.iloc[user_id]
            content = contents_df.iloc[content_id]
            
            # Generate timestamp with temporal patterns
            days_offset = np.random.randint(0, date_range)
            timestamp = start_date + timedelta(days=days_offset)
            
            # Compute impression probability based on user-content compatibility
            compatibility = self._compute_compatibility(user, content)
            impression_prob = min(0.8, compatibility * 0.6 + 0.2)  # Base impression rate
            
            if np.random.random() < impression_prob:
                impressions.append({
                    'user_id': user_id,
                    'content_id': content_id,
                    'timestamp': timestamp,
                    'compatibility_score': compatibility
                })
        
        return pd.DataFrame(impressions)
    
    def generate_conversions(self, impressions_df: pd.DataFrame, 
                           users_df: pd.DataFrame, contents_df: pd.DataFrame) -> pd.DataFrame:
        """Generate conversion events from impressions."""
        conversions = []
        
        for _, impression in impressions_df.iterrows():
            user_id = impression['user_id']
            content_id = impression['content_id']
            
            user = users_df.iloc[user_id]
            content = contents_df.iloc[content_id]
            
            # Compute conversion probability
            base_conversion_rate = self.conversion_rate
            compatibility = impression['compatibility_score']
            
            # Factors affecting conversion
            type_factor = user['content_type_preference'][content['content_type']]
            popularity_factor = user['popularity_preference'] * content['popularity']
            recency_factor = user['recency_preference'] * content['recency']
            
            # Device factor (web users convert more)
            device_factor = 1.2 if user['device_type'] == 1 else 1.0
            
            # Quality factor
            quality_factor = content['quality_score']
            
            # Compute final conversion probability
            # Use a more balanced approach - add some factors instead of multiplying all
            weighted_sum = (0.4 * compatibility + 
                          0.3 * type_factor + 
                          0.2 * popularity_factor + 
                          0.1 * recency_factor)
            
            conversion_prob = (base_conversion_rate * 
                             weighted_sum * 
                             device_factor * 
                             quality_factor * 
                             2.0)  # Boost factor to make conversions more likely
            
            conversion_prob = min(0.5, conversion_prob)  # Cap at 50%
            
            # Generate conversion event
            if np.random.random() < conversion_prob:
                # Conversion happens within 1 hour of impression
                conversion_delay = np.random.exponential(1800)  # 30 minutes average
                conversion_time = impression['timestamp'] + timedelta(seconds=conversion_delay)
                
                conversions.append({
                    'user_id': user_id,
                    'content_id': content_id,
                    'impression_timestamp': impression['timestamp'],
                    'conversion_timestamp': conversion_time,
                    'conversion_value': np.random.lognormal(2, 1),
                    'conversion_type': np.random.choice(['purchase', 'signup', 'download', 'click'])
                })
        
        return pd.DataFrame(conversions)
    
    def _compute_compatibility(self, user: pd.Series, content: pd.Series) -> float:
        """Compute user-content compatibility score."""
        # Content type compatibility
        type_compat = user['content_type_preference'][content['content_type']]
        
        # Popularity compatibility
        popularity_compat = 1.0 - abs(user['popularity_preference'] - content['popularity'])
        
        # Recency compatibility
        recency_compat = 1.0 - abs(user['recency_preference'] - content['recency'])
        
        # Quality compatibility (users prefer higher quality content)
        quality_compat = content['quality_score']
        
        # Weighted average
        compatibility = (0.4 * type_compat + 
                        0.3 * popularity_compat + 
                        0.2 * recency_compat + 
                        0.1 * quality_compat)
        
        return max(0.0, min(1.0, compatibility))
    
    def generate_historical_data(self, users_df: pd.DataFrame, 
                               contents_df: pd.DataFrame) -> Dict[int, Dict]:
        """Generate historical consumption data for each user."""
        historical_data = {}
        
        for user_id in range(self.n_users):
            # Generate historical content consumption (last month)
            n_historical = np.random.poisson(15)  # Average 15 historical interactions
            n_historical = min(n_historical, self.max_historical_items)
            
            historical_contents = []
            for _ in range(n_historical):
                content_id = np.random.randint(0, self.n_contents)
                content = contents_df.iloc[content_id]
                
                # Create content embedding based on type, popularity, recency
                content_embedding = np.array([
                    content['content_type'] / (self.content_type_dim - 1),  # Normalize type
                    content['popularity'],
                    content['recency'],
                    content['quality_score'],
                    content['engagement_score']
                ])
                
                # Pad to historical_content_dim
                if len(content_embedding) < self.historical_content_dim:
                    padding = np.zeros(self.historical_content_dim - len(content_embedding))
                    content_embedding = np.concatenate([content_embedding, padding])
                
                historical_contents.append(content_embedding)
            
            # Pad to max_historical_items
            while len(historical_contents) < self.max_historical_items:
                historical_contents.append(np.zeros(self.historical_content_dim))
            
            # Generate session intent data (contents searched/clicked in current session)
            n_session = np.random.poisson(3)  # Average 3 session interactions
            n_session = min(n_session, self.max_session_items)
            
            session_contents = []
            for _ in range(n_session):
                content_id = np.random.randint(0, self.n_contents)
                content = contents_df.iloc[content_id]
                
                # Create session intent embedding
                session_embedding = np.array([
                    content['content_type'] / (self.content_type_dim - 1),
                    content['popularity'],
                    content['recency']
                ])
                
                # Pad to session_intent_dim
                if len(session_embedding) < self.session_intent_dim:
                    padding = np.zeros(self.session_intent_dim - len(session_embedding))
                    session_embedding = np.concatenate([session_embedding, padding])
                
                session_contents.append(session_embedding)
            
            # Pad to max_session_items
            while len(session_contents) < self.max_session_items:
                session_contents.append(np.zeros(self.session_intent_dim))
            
            historical_data[user_id] = {
                'historical_content': np.array(historical_contents),
                'session_intent': np.array(session_contents),
                'historical_mask': np.array([1] * n_historical + [0] * (self.max_historical_items - n_historical)),
                'session_mask': np.array([1] * n_session + [0] * (self.max_session_items - n_session))
            }
        
        return historical_data
    
    def generate_complete_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        """Generate complete dataset with all components."""
        print("Generating simplified user data...")
        users_df = self.generate_user_data()
        
        print("Generating simplified content data...")
        contents_df = self.generate_content_data()
        
        print("Generating historical data...")
        historical_data = self.generate_historical_data(users_df, contents_df)
        
        print("Generating impression events...")
        impressions_df = self.generate_impressions(users_df, contents_df)
        
        print("Generating conversion events...")
        conversions_df = self.generate_conversions(impressions_df, users_df, contents_df)
        
        print(f"Generated {len(users_df)} users, {len(contents_df)} contents")
        print(f"Generated {len(impressions_df)} impressions, {len(conversions_df)} conversions")
        print(f"Conversion rate: {len(conversions_df) / len(impressions_df):.3f}")
        
        return users_df, contents_df, impressions_df, conversions_df, historical_data
