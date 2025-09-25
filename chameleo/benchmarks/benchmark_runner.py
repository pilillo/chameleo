"""
Comprehensive benchmarking runner for two-tower models.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Callable
from tqdm import tqdm
import json
from pathlib import Path

from ..models.base import BaseTwoTowerModel
from ..conversion.evaluator import ConversionEvaluator
from .trainer import ConversionTrainer


class BenchmarkRunner:
    """
    Comprehensive benchmarking suite for two-tower conversion models.
    """
    
    def __init__(self, 
                 models: Dict[str, BaseTwoTowerModel],
                 device: Optional[torch.device] = None):
        """
        Initialize benchmark runner.
        
        Args:
            models: Dictionary mapping model names to model instances
            device: Device to run experiments on
        """
        self.models = models
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.results = {}
        self.evaluator = ConversionEvaluator()
        
        # Move models to device
        for model in self.models.values():
            model.to(self.device)
    
    def run_benchmark(self,
                     train_loader: DataLoader,
                     val_loader: DataLoader, 
                     test_loader: DataLoader,
                     epochs: int = 10,
                     learning_rate: float = 0.001,
                     loss_fn: Optional[nn.Module] = None,
                     save_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Run comprehensive benchmark across all models.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            epochs: Number of training epochs
            learning_rate: Learning rate for optimization
            loss_fn: Loss function (default: model-specific)
            save_path: Path to save results
            
        Returns:
            Dictionary containing benchmark results
        """
        results = {}
        
        for model_name, model in self.models.items():
            print(f"\n{'='*50}")
            print(f"Benchmarking {model_name}")
            print(f"{'='*50}")
            
            # Create trainer
            trainer = ConversionTrainer(model, self.device, self.evaluator)
            
            # Choose appropriate loss function based on model type
            if loss_fn is None:
                if hasattr(model, 'conversion_head'):
                    # Conversion model - use BCE loss
                    model_loss_fn = nn.BCELoss()
                else:
                    # Base two-tower model - use MSE loss for similarity scores
                    model_loss_fn = nn.MSELoss()
            else:
                model_loss_fn = loss_fn
            
            # Train model
            train_history = trainer.train(
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=epochs,
                learning_rate=learning_rate,
                loss_fn=model_loss_fn
            )
            
            # Evaluate model
            test_metrics = trainer.evaluate(test_loader)
            
            # Collect results
            results[model_name] = {
                'train_history': train_history,
                'test_metrics': test_metrics,
                'model_params': model.count_parameters() if hasattr(model, 'count_parameters') else 0,
                'config': model.config
            }
            
            print(f"\nTest Results for {model_name}:")
            for metric, value in test_metrics.items():
                print(f"  {metric}: {value:.4f}")
        
        # Save results if path provided
        if save_path:
            self._save_results(results, save_path)
        
        self.results = results
        return results
    
    def _save_results(self, results: Dict[str, Any], save_path: str):
        """Save benchmark results to file."""
        save_dir = Path(save_path).parent
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert torch tensors to lists for JSON serialization
        serializable_results = {}
        for model_name, model_results in results.items():
            serializable_results[model_name] = {
                'train_history': {
                    k: v if isinstance(v, list) else [float(x) for x in v]
                    for k, v in model_results['train_history'].items()
                },
                'test_metrics': {
                    k: float(v) for k, v in model_results['test_metrics'].items()
                },
                'model_params': model_results['model_params'],
                'config': model_results['config']
            }
        
        with open(save_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to {save_path}")
    
    def get_best_model(self, metric: str = 'auc_roc', higher_is_better: bool = True) -> str:
        """
        Get the name of the best performing model.
        
        Args:
            metric: Metric to use for comparison
            higher_is_better: Whether higher values are better for this metric
            
        Returns:
            Name of the best model
        """
        if not self.results:
            raise ValueError("No benchmark results available. Run benchmark first.")
        
        best_model = None
        best_value = float('-inf') if higher_is_better else float('inf')
        
        for model_name, results in self.results.items():
            if metric not in results['test_metrics']:
                continue
                
            value = results['test_metrics'][metric]
            
            if (higher_is_better and value > best_value) or \
               (not higher_is_better and value < best_value):
                best_value = value
                best_model = model_name
        
        return best_model
    
    def compare_models(self, metrics: List[str] = None) -> pd.DataFrame:
        """
        Compare models across multiple metrics.
        
        Args:
            metrics: List of metrics to compare (default: all available)
            
        Returns:
            DataFrame with model comparison
        """
        if not self.results:
            raise ValueError("No benchmark results available. Run benchmark first.")
        
        import pandas as pd
        
        # Get all available metrics
        if metrics is None:
            all_metrics = set()
            for results in self.results.values():
                all_metrics.update(results['test_metrics'].keys())
            metrics = sorted(list(all_metrics))
        
        # Create comparison DataFrame
        comparison_data = []
        for model_name, results in self.results.items():
            row = {'model': model_name}
            for metric in metrics:
                row[metric] = results['test_metrics'].get(metric, np.nan)
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)
    
    def plot_training_curves(self, 
                           metrics: List[str] = ['train_loss', 'val_loss'],
                           save_path: Optional[str] = None):
        """
        Plot training curves for all models.
        
        Args:
            metrics: List of metrics to plot
            save_path: Optional path to save plot
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("Matplotlib not available. Install with: pip install matplotlib")
            return
        
        if not self.results:
            raise ValueError("No benchmark results available. Run benchmark first.")
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
        if len(metrics) == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            ax = axes[i]
            
            for model_name, results in self.results.items():
                if metric in results['train_history']:
                    values = results['train_history'][metric]
                    ax.plot(values, label=model_name, marker='o')
            
            ax.set_title(f'{metric.replace("_", " ").title()}')
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
