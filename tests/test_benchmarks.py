"""
Unit tests for benchmarking utilities.
"""

import pytest
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from chameleo.benchmarks import BenchmarkRunner, ConversionTrainer
from chameleo.models import TwoTowerModel, ConversionTwoTowerModel
from chameleo.conversion import ConversionEvaluator


class TestConversionTrainer:
    """Test conversion trainer."""
    
    def test_initialization(self, two_tower_model, device):
        """Test trainer initialization."""
        trainer = ConversionTrainer(two_tower_model, device)
        
        assert trainer.model == two_tower_model
        assert trainer.device == device
        assert trainer.train_history['train_loss'] == []
        assert trainer.train_history['val_loss'] == []
    
    def test_train_epoch(self, two_tower_model, conversion_model, sample_batch, device):
        """Test training for one epoch."""
        from torch.utils.data import DataLoader
        
        user_features, content_features, targets = sample_batch
        
        # Create a simple dataset
        class SimpleDataset:
            def __init__(self, user_features, content_features, targets):
                self.user_features = user_features
                self.content_features = content_features
                self.targets = targets
            
            def __len__(self):
                return len(self.targets)
            
            def __getitem__(self, idx):
                return (
                    {k: v[idx] for k, v in self.user_features.items()},
                    {k: v[idx] for k, v in self.content_features.items()},
                    self.targets[idx]
                )
        
        dataset = SimpleDataset(user_features, content_features, targets)
        data_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        trainer = ConversionTrainer(conversion_model, device)
        
        # Test training epoch
        train_loss, train_metrics = trainer._train_epoch(data_loader, torch.nn.BCELoss(), torch.optim.Adam(conversion_model.parameters()))
        
        assert isinstance(train_loss, float)
        assert train_loss >= 0
        assert isinstance(train_metrics, dict)
    
    def test_validate_epoch(self, two_tower_model, conversion_model, sample_batch, device):
        """Test validation for one epoch."""
        from torch.utils.data import DataLoader
        
        user_features, content_features, targets = sample_batch
        
        # Create a simple dataset
        class SimpleDataset:
            def __init__(self, user_features, content_features, targets):
                self.user_features = user_features
                self.content_features = content_features
                self.targets = targets
        
            def __len__(self):
                return len(self.targets)
        
            def __getitem__(self, idx):
                return (
                    {k: v[idx] for k, v in self.user_features.items()},
                    {k: v[idx] for k, v in self.content_features.items()},
                    self.targets[idx]
                )
        
        dataset = SimpleDataset(user_features, content_features, targets)
        data_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        trainer = ConversionTrainer(conversion_model, device)
        
        # Test validation epoch
        val_loss, val_metrics = trainer._validate_epoch(data_loader, torch.nn.BCELoss())
        
        assert isinstance(val_loss, float)
        assert val_loss >= 0
        assert isinstance(val_metrics, dict)
    
    def test_save_load_checkpoint(self, two_tower_model, conversion_model, sample_batch, device, tmp_path):
        """Test checkpoint saving and loading."""
        user_features, content_features, targets = sample_batch
        
        trainer = ConversionTrainer(conversion_model, device)
        
        # Add some fake history
        trainer.train_history['train_loss'] = [0.5, 0.4, 0.3]
        trainer.train_history['val_loss'] = [0.6, 0.5, 0.4]
        
        # Save checkpoint
        checkpoint_path = tmp_path / "test_checkpoint.pth"
        trainer._save_checkpoint(epoch=2, val_loss=0.4)
        
        # Check file exists (saved in current directory)
        assert Path("best_model_checkpoint.pth").exists()
        
        # Load checkpoint
        loaded_epoch = trainer.load_checkpoint("best_model_checkpoint.pth")
        
        assert loaded_epoch == 2
        assert trainer.train_history['train_loss'] == [0.5, 0.4, 0.3]
        assert trainer.train_history['val_loss'] == [0.6, 0.5, 0.4]
    
    def test_evaluate(self, two_tower_model, sample_batch, device):
        """Test model evaluation."""
        from torch.utils.data import DataLoader
        
        user_features, content_features, targets = sample_batch
        
        # Create a simple dataset
        class SimpleDataset:
            def __init__(self, user_features, content_features, targets):
                self.user_features = user_features
                self.content_features = content_features
                self.targets = targets
            
            def __len__(self):
                return len(self.targets)
            
            def __getitem__(self, idx):
                return (
                    {k: v[idx] for k, v in self.user_features.items()},
                    {k: v[idx] for k, v in self.content_features.items()},
                    self.targets[idx]
                )
        
        dataset = SimpleDataset(user_features, content_features, targets)
        data_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        evaluator = ConversionEvaluator()
        trainer = ConversionTrainer(two_tower_model, device, evaluator)
        
        # Test evaluation
        metrics = trainer.evaluate(data_loader)
        
        assert isinstance(metrics, dict)
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics


class TestBenchmarkRunner:
    """Test benchmark runner."""
    
    def test_initialization(self, two_tower_model, conversion_model, device):
        """Test benchmark runner initialization."""
        models = {
            'TwoTower': two_tower_model,
            'Conversion': conversion_model
        }
        
        runner = BenchmarkRunner(models, device)
        
        assert len(runner.models) == 2
        assert 'TwoTower' in runner.models
        assert 'Conversion' in runner.models
        assert runner.device == device
    
    def test_run_benchmark(self, two_tower_model, conversion_model, sample_batch, device):
        """Test benchmark execution."""
        from torch.utils.data import DataLoader
        
        user_features, content_features, targets = sample_batch
        
        # Create datasets
        class SimpleDataset:
            def __init__(self, user_features, content_features, targets):
                self.user_features = user_features
                self.content_features = content_features
                self.targets = targets
            
            def __len__(self):
                return len(self.targets)
            
            def __getitem__(self, idx):
                return (
                    {k: v[idx] for k, v in self.user_features.items()},
                    {k: v[idx] for k, v in self.content_features.items()},
                    self.targets[idx]
                )
        
        dataset = SimpleDataset(user_features, content_features, targets)
        train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        test_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        models = {
            'TwoTower': two_tower_model,
            'Conversion': conversion_model
        }
        
        runner = BenchmarkRunner(models, device)
        
        # Run benchmark with minimal epochs
        results = runner.run_benchmark(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=2  # Minimal for testing
        )
        
        # Check results structure
        assert isinstance(results, dict)
        assert 'TwoTower' in results
        assert 'Conversion' in results
        
        for model_name, model_results in results.items():
            assert 'train_history' in model_results
            assert 'test_metrics' in model_results
            assert 'model_params' in model_results
            assert 'config' in model_results
            
            # Check train history
            assert 'train_loss' in model_results['train_history']
            assert 'val_loss' in model_results['train_history']
            assert len(model_results['train_history']['train_loss']) == 2
            
            # Check test metrics
            assert 'accuracy' in model_results['test_metrics']
            assert 'precision' in model_results['test_metrics']
            assert 'recall' in model_results['test_metrics']
    
    def test_get_best_model(self, two_tower_model, conversion_model, sample_batch, device):
        """Test best model selection."""
        from torch.utils.data import DataLoader
        
        user_features, content_features, targets = sample_batch
        
        # Create datasets
        class SimpleDataset:
            def __init__(self, user_features, content_features, targets):
                self.user_features = user_features
                self.content_features = content_features
                self.targets = targets
            
            def __len__(self):
                return len(self.targets)
            
            def __getitem__(self, idx):
                return (
                    {k: v[idx] for k, v in self.user_features.items()},
                    {k: v[idx] for k, v in self.content_features.items()},
                    self.targets[idx]
                )
        
        dataset = SimpleDataset(user_features, content_features, targets)
        train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        test_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        models = {
            'TwoTower': two_tower_model,
            'Conversion': conversion_model
        }
        
        runner = BenchmarkRunner(models, device)
        
        # Run benchmark
        results = runner.run_benchmark(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=1
        )
        
        # Test best model selection
        best_model = runner.get_best_model('auc_roc', higher_is_better=True)
        assert best_model in ['TwoTower', 'Conversion']
        
        # Test with different metric
        best_model = runner.get_best_model('accuracy', higher_is_better=True)
        assert best_model in ['TwoTower', 'Conversion']
    
    def test_compare_models(self, two_tower_model, conversion_model, sample_batch, device):
        """Test model comparison."""
        from torch.utils.data import DataLoader
        
        user_features, content_features, targets = sample_batch
        
        # Create datasets
        class SimpleDataset:
            def __init__(self, user_features, content_features, targets):
                self.user_features = user_features
                self.content_features = content_features
                self.targets = targets
            
            def __len__(self):
                return len(self.targets)
            
            def __getitem__(self, idx):
                return (
                    {k: v[idx] for k, v in self.user_features.items()},
                    {k: v[idx] for k, v in self.content_features.items()},
                    self.targets[idx]
                )
        
        dataset = SimpleDataset(user_features, content_features, targets)
        train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        test_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        models = {
            'TwoTower': two_tower_model,
            'Conversion': conversion_model
        }
        
        runner = BenchmarkRunner(models, device)
        
        # Run benchmark
        results = runner.run_benchmark(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=1
        )
        
        # Test model comparison
        comparison_df = runner.compare_models(['auc_roc', 'accuracy'])
        
        assert len(comparison_df) == 2  # Two models
        assert 'model' in comparison_df.columns
        assert 'auc_roc' in comparison_df.columns
        assert 'accuracy' in comparison_df.columns
        
        # Check that all values are numeric
        for col in ['auc_roc', 'accuracy']:
            assert comparison_df[col].dtype in [np.float64, np.int64]
    
    def test_save_results(self, two_tower_model, conversion_model, sample_batch, device, tmp_path):
        """Test results saving."""
        from torch.utils.data import DataLoader
        
        user_features, content_features, targets = sample_batch
        
        # Create datasets
        class SimpleDataset:
            def __init__(self, user_features, content_features, targets):
                self.user_features = user_features
                self.content_features = content_features
                self.targets = targets
            
            def __len__(self):
                return len(self.targets)
            
            def __getitem__(self, idx):
                return (
                    {k: v[idx] for k, v in self.user_features.items()},
                    {k: v[idx] for k, v in self.content_features.items()},
                    self.targets[idx]
                )
        
        dataset = SimpleDataset(user_features, content_features, targets)
        train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        test_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        models = {
            'TwoTower': two_tower_model,
            'Conversion': conversion_model
        }
        
        runner = BenchmarkRunner(models, device)
        
        # Run benchmark
        results = runner.run_benchmark(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=1,
            save_path=str(tmp_path / "test_results.json")
        )
        
        # Check that results file was created
        assert (tmp_path / "test_results.json").exists()
        
        # Check that file is valid JSON
        import json
        with open(tmp_path / "test_results.json", 'r') as f:
            saved_results = json.load(f)
        
        assert isinstance(saved_results, dict)
        assert 'TwoTower' in saved_results
        assert 'Conversion' in saved_results
