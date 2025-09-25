"""
Main example for two-tower conversion modeling with focused feature sets.

This example demonstrates the two-tower architecture with:
- User features: demographics, device info, location, historical consumption, session intent
- Content features: type, popularity, recency
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import sys
import os

# Add parent directory to path to import chameleo
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chameleo.models import TwoTowerModel, ConversionTwoTowerModel
from chameleo.conversion import ConversionDataGenerator
from chameleo.benchmarks import BenchmarkRunner, ConversionTrainer
from chameleo.metrics import *


def prepare_conversion_data(users_df, contents_df, impressions_df, conversions_df, historical_data):
    """Prepare data for two-tower conversion modeling with simplified features."""
    
    # Define country and language mappings
    countries = ['US', 'UK', 'CA', 'DE', 'FR', 'IT', 'ES', 'NL', 'SE', 'NO']
    languages = ['en', 'de', 'fr', 'it', 'es', 'nl', 'sv', 'no']
    
    def encode_country(country):
        country_onehot = np.zeros(10)
        if country in countries:
            country_idx = countries.index(country)
            country_onehot[country_idx] = 1.0
        return country_onehot
    
    def encode_language(language):
        language_onehot = np.zeros(8)
        if language in languages:
            language_idx = languages.index(language)
            language_onehot[language_idx] = 1.0
        return language_onehot
    
    # Create positive samples (impressions that led to conversions)
    conversion_user_ids = conversions_df['user_id'].values
    conversion_content_ids = conversions_df['content_id'].values
    
    # Create negative samples (impressions that didn't lead to conversions)
    n_negatives = len(conversions_df) * 4  # 4:1 negative to positive ratio
    negative_impressions = impressions_df.sample(n=n_negatives, random_state=42)
    
    # Combine positive and negative samples
    all_samples = []
    
    # Add positive samples
    for _, conv in conversions_df.iterrows():
        user_id = conv['user_id']
        content_id = conv['content_id']
        
        # Get user and content data
        user = users_df.iloc[user_id]
        content = contents_df.iloc[content_id]
        
        # Prepare user features
        user_features = {
            'demographics': np.array([
                user['age'] / 100,  # Normalize age
                user['gender']
            ]),
            'device_info': np.array([
                user['device_type'],  # 0: mobile, 1: web
                user['screen_width'] / 2000,  # Normalize screen width
                user['screen_height'] / 2000,  # Normalize screen height
            ]),
            'country': encode_country(user['country']),  # One-hot encoded country
            'language': encode_language(user['language']),  # One-hot encoded language
            'historical_content': historical_data[user_id]['historical_content'].mean(axis=0),
            'session_intent': historical_data[user_id]['session_intent'].mean(axis=0),
            'conversion_history': np.zeros(16)  # Dummy conversion history
        }
        
        # Prepare content features
        content_type_onehot = np.zeros(10)  # 10 content types
        content_type_onehot[content['content_type']] = 1.0
        
        content_features = {
            'content_type': content_type_onehot,
            'features': np.array([
                content['popularity'],
                content['recency']
            ])
        }
        
        all_samples.append({
            'user_features': user_features,
            'content_features': content_features,
            'conversion': 1.0,
            'user_id': user_id,
            'content_id': content_id
        })
    
    # Add negative samples
    for _, imp in negative_impressions.iterrows():
        user_id = imp['user_id']
        content_id = imp['content_id']
        
        # Skip if this impression led to conversion
        if user_id in conversion_user_ids and content_id in conversion_content_ids:
            continue
        
        user = users_df.iloc[user_id]
        content = contents_df.iloc[content_id]
        
        # Prepare user features (same as positive samples)
        user_features = {
            'demographics': np.array([
                user['age'] / 100,
                user['gender']
            ]),
            'device_info': np.array([
                user['device_type'],
                user['screen_width'] / 2000,
                user['screen_height'] / 2000,
            ]),
            'country': encode_country(user['country']),  # One-hot encoded country
            'language': encode_language(user['language']),  # One-hot encoded language
            'historical_content': historical_data[user_id]['historical_content'].mean(axis=0),
            'session_intent': historical_data[user_id]['session_intent'].mean(axis=0),
            'conversion_history': np.zeros(16)  # Dummy conversion history
        }
        
        # Prepare content features
        content_type_onehot = np.zeros(10)
        content_type_onehot[content['content_type']] = 1.0
        
        content_features = {
            'content_type': content_type_onehot,
            'features': np.array([
                content['popularity'],
                content['recency']
            ])
        }
        
        all_samples.append({
            'user_features': user_features,
            'content_features': content_features,
            'conversion': 0.0,
            'user_id': user_id,
            'content_id': content_id
        })
    
    return all_samples


def create_data_loaders(samples, batch_size=128, test_size=0.2, val_size=0.2):
    """Create train/val/test data loaders."""
    
    # Split data
    train_samples, test_samples = train_test_split(samples, test_size=test_size, random_state=42)
    train_samples, val_samples = train_test_split(train_samples, test_size=val_size, random_state=42)
    
    def collate_fn(batch):
        """Custom collate function for two-tower data."""
        user_features = {}
        content_features = {}
        conversions = []
        user_ids = []
        content_ids = []
        
        for sample in batch:
            # Collect user features
            for key, value in sample['user_features'].items():
                if key not in user_features:
                    user_features[key] = []
                user_features[key].append(torch.FloatTensor(value))
            
            # Collect content features
            for key, value in sample['content_features'].items():
                if key not in content_features:
                    content_features[key] = []
                content_features[key].append(torch.FloatTensor(value))
            
            conversions.append(torch.FloatTensor([sample['conversion']]))
            user_ids.append(sample['user_id'])
            content_ids.append(sample['content_id'])
        
        # Stack tensors
        for key in user_features:
            user_features[key] = torch.stack(user_features[key])
        
        for key in content_features:
            content_features[key] = torch.stack(content_features[key])
        
        conversions = torch.stack(conversions)
        
        return user_features, content_features, conversions
    
    # Create data loaders
    train_loader = DataLoader(train_samples, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_samples, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_samples, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    return train_loader, val_loader, test_loader


def main():
    """Main example function."""
    
    print("="*60)
    print("Chameleo Two-Tower Conversion Modeling Example")
    print("="*60)
    
    # Configuration
    config = {
        'n_users': 5000,
        'n_contents': 2000,
        'n_impressions': 50000,
        'conversion_rate': 0.05,
        'random_seed': 42,
        'user_demographic_dim': 2,  # age, gender only
        'device_info_dim': 3,
        'country_dim': 10,  # number of countries
        'language_dim': 8,  # number of languages
        'historical_content_dim': 64,
        'session_intent_dim': 32,
        'conversion_history_dim': 16,
        'content_type_dim': 10,
        'content_feature_dim': 2,
        'max_historical_items': 50,
        'max_session_items': 10
    }
    
    print(f"Configuration: {config}")
    
    # Generate synthetic data
    print("\nGenerating conversion data...")
    data_generator = ConversionDataGenerator(config)
    users_df, contents_df, impressions_df, conversions_df, historical_data = data_generator.generate_complete_dataset()
    
    print(f"\nData Summary:")
    print(f"  Users: {len(users_df)}")
    print(f"  Contents: {len(contents_df)}")
    print(f"  Impressions: {len(impressions_df)}")
    print(f"  Conversions: {len(conversions_df)}")
    print(f"  Conversion Rate: {len(conversions_df) / len(impressions_df):.3f}")
    
    # Show feature distributions
    print(f"\nUser Feature Distributions:")
    print(f"  Device Types: {users_df['device_type'].value_counts().to_dict()}")
    print(f"  Countries: {users_df['country'].value_counts().head().to_dict()}")
    print(f"  Languages: {users_df['language'].value_counts().head().to_dict()}")
    
    print(f"\nContent Feature Distributions:")
    print(f"  Content Types: {contents_df['content_type'].value_counts().to_dict()}")
    print(f"  Popularity - Mean: {contents_df['popularity'].mean():.3f}, Std: {contents_df['popularity'].std():.3f}")
    print(f"  Recency - Mean: {contents_df['recency'].mean():.3f}, Std: {contents_df['recency'].std():.3f}")
    
    # Prepare data for modeling
    print("\nPreparing data for modeling...")
    samples = prepare_conversion_data(users_df, contents_df, impressions_df, conversions_df, historical_data)
    print(f"Total samples: {len(samples)}")
    print(f"Positive samples: {sum(s['conversion'] for s in samples)}")
    print(f"Negative samples: {len(samples) - sum(s['conversion'] for s in samples)}")
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(samples, batch_size=128)
    
    # Define models
    print("\nInitializing models...")
    
    # Two-tower model
    two_tower_model = TwoTowerModel({
        'embedding_dim': 128,
        'user_demographic_dim': 2,  # age, gender only
        'device_info_dim': 3,
        'country_dim': 10,  # number of countries
        'language_dim': 8,  # number of languages
        'historical_content_dim': 64,
        'session_intent_dim': 32,
        'content_type_dim': 10,
        'content_feature_dim': 2,
        'user_tower_hidden_dims': [256, 128],
        'content_tower_hidden_dims': [128, 64],
        'dropout_rate': 0.2,
        'similarity_function': 'cosine'
    })
    
    # Conversion two-tower model
    conversion_model = ConversionTwoTowerModel({
        'embedding_dim': 128,
        'user_demographic_dim': 2,  # age, gender only
        'device_info_dim': 3,
        'country_dim': 10,  # number of countries
        'language_dim': 8,  # number of languages
        'historical_content_dim': 64,
        'session_intent_dim': 32,
        'conversion_history_dim': 16,
        'content_type_dim': 10,
        'content_feature_dim': 2,
        'user_tower_hidden_dims': [256, 128],
        'content_tower_hidden_dims': [128, 64],
        'dropout_rate': 0.2,
        'similarity_function': 'cosine',
        'use_focal_loss': True,
        'focal_alpha': 0.25,
        'focal_gamma': 2.0
    })
    
    # Run benchmark
    print("\nRunning benchmark...")
    models = {
        'TwoTower': two_tower_model,
        'ConversionTwoTower': conversion_model
    }
    
    benchmark = BenchmarkRunner(models)
    results = benchmark.run_benchmark(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        epochs=20,
        learning_rate=0.001,
        save_path='conversion_benchmark_results.json'
    )
    
    # Print results
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    
    for model_name, model_results in results.items():
        print(f"\n{model_name}:")
        print(f"  Parameters: {model_results['model_params']:,}")
        
        test_metrics = model_results['test_metrics']
        for metric, value in test_metrics.items():
            print(f"  {metric.upper()}: {value:.4f}")
    
    # Find best model
    best_model = benchmark.get_best_model('auc_roc', higher_is_better=True)
    print(f"\nBest model (by AUC-ROC): {best_model}")
    
    # Model comparison
    print("\nModel Comparison:")
    comparison_df = benchmark.compare_models(['auc_roc', 'precision', 'recall', 'f1_score'])
    print(comparison_df.to_string(index=False))
    
    # Feature importance analysis
    print("\n" + "="*60)
    print("FEATURE ANALYSIS")
    print("="*60)
    
    # Analyze user features
    print("\nUser Feature Analysis:")
    print(f"  Demographics: {config['user_demographic_dim']} features (age, gender)")
    print(f"  Device Info: {config['device_info_dim']} features (type, screen_width, screen_height)")
    print(f"  Location: {config['country_dim'] + config['language_dim']} features (country, language - one-hot encoded)")
    print(f"  Historical Content: {config['historical_content_dim']}D embeddings from last month")
    print(f"  Session Intent: {config['session_intent_dim']}D embeddings from current session")
    
    # Analyze content features
    print("\nContent Feature Analysis:")
    print(f"  Content Type: {config['content_type_dim']} categories (one-hot encoded)")
    print(f"  Popularity: 0.0-1.0 (consumption frequency / total consumption)")
    print(f"  Recency: 0.0-1.0 (age from publication, 1.0 = most recent)")
    
    print("\n" + "="*60)
    print("Example completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
