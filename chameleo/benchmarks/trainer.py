"""
Training utilities for two-tower conversion models.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Any, Optional, Callable, Tuple
from tqdm import tqdm
import time
import numpy as np

from ..models.base import BaseTwoTowerModel
from ..conversion.evaluator import ConversionEvaluator


class ConversionTrainer:
    """
    Trainer for two-tower conversion models.
    """
    
    def __init__(self, 
                 model: BaseTwoTowerModel,
                 device: Optional[torch.device] = None,
                 evaluator: Optional[ConversionEvaluator] = None):
        """
        Initialize trainer.
        
        Args:
            model: The two-tower model to train
            device: Device to train on
            evaluator: Optional evaluator for metrics
        """
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.evaluator = evaluator or ConversionEvaluator()
        
        # Move model to device
        self.model.to(self.device)
        
        # Training history
        self.train_history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': []
        }
    
    def train(self,
              train_loader: DataLoader,
              val_loader: DataLoader,
              epochs: int = 10,
              learning_rate: float = 0.001,
              loss_fn: Optional[nn.Module] = None,
              optimizer: Optional[torch.optim.Optimizer] = None,
              scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
              eval_every: int = 1,
              save_best: bool = True,
              patience: int = 5) -> Dict[str, List]:
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of training epochs
            learning_rate: Learning rate for optimization
            loss_fn: Loss function (default: focal loss for conversion models)
            optimizer: Optimizer (default: Adam)
            scheduler: Learning rate scheduler
            eval_every: Evaluate every N epochs
            save_best: Whether to save best model
            patience: Early stopping patience
            
        Returns:
            Training history dictionary
        """
        # Setup loss function
        if loss_fn is None:
            if hasattr(self.model, 'focal_loss'):
                loss_fn = self.model.focal_loss
            else:
                loss_fn = nn.BCELoss()
        
        # Setup optimizer
        if optimizer is None:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Setup scheduler
        if scheduler is None:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, patience=3, factor=0.5, verbose=True
            )
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training phase
            train_loss, train_metrics = self._train_epoch(train_loader, loss_fn, optimizer)
            
            # Validation phase
            val_loss, val_metrics = self._validate_epoch(val_loader, loss_fn)
            
            # Update learning rate
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
            
            # Store history
            self.train_history['train_loss'].append(train_loss)
            self.train_history['val_loss'].append(val_loss)
            self.train_history['train_metrics'].append(train_metrics)
            self.train_history['val_metrics'].append(val_metrics)
            
            # Print progress
            print(f"Epoch {epoch+1}/{epochs}:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            
            if train_metrics:
                print(f"  Train Metrics: {train_metrics}")
            if val_metrics:
                print(f"  Val Metrics: {val_metrics}")
            
            # Save best model
            if save_best and val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self._save_checkpoint(epoch, val_loss)
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        return self.train_history
    
    def _train_epoch(self, 
                    train_loader: DataLoader, 
                    loss_fn: Callable,
                    optimizer: torch.optim.Optimizer) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in tqdm(train_loader, desc="Training"):
            user_features, content_features, targets = batch
            
            # Move to device
            user_features = {k: v.to(self.device) for k, v in user_features.items()}
            content_features = {k: v.to(self.device) for k, v in content_features.items()}
            targets = targets.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            predictions = self.model(user_features, content_features)
            
            # Compute loss
            if hasattr(self.model, 'focal_loss'):
                loss = self.model.focal_loss(predictions, targets)
            else:
                loss = loss_fn(predictions, targets)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        # Compute metrics
        metrics = {}
        if self.evaluator:
            # Note: This is a simplified version - in practice you'd want to evaluate on a subset
            # to avoid expensive computation every epoch
            pass
        
        return avg_loss, metrics
    
    def _validate_epoch(self, 
                       val_loader: DataLoader, 
                       loss_fn: Callable) -> Tuple[float, Dict[str, float]]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                user_features, content_features, targets = batch
                
                # Move to device
                user_features = {k: v.to(self.device) for k, v in user_features.items()}
                content_features = {k: v.to(self.device) for k, v in content_features.items()}
                targets = targets.to(self.device)
                
                # Forward pass
                predictions = self.model(user_features, content_features)
                
                # Compute loss
                if hasattr(self.model, 'focal_loss'):
                    loss = self.model.focal_loss(predictions, targets)
                else:
                    loss = loss_fn(predictions, targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        # Compute metrics
        metrics = {}
        if self.evaluator:
            # Note: This is a simplified version - in practice you'd want to evaluate on a subset
            # to avoid expensive computation every epoch
            pass
        
        return avg_loss, metrics
    
    def _save_checkpoint(self, epoch: int, val_loss: float):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'val_loss': val_loss,
            'train_history': self.train_history
        }
        torch.save(checkpoint, 'best_model_checkpoint.pth')
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.train_history = checkpoint['train_history']
        return checkpoint['epoch']
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """Evaluate model on test set."""
        if not self.evaluator:
            raise ValueError("No evaluator provided")
        
        return self.evaluator.evaluate_conversion_model(
            self.model, test_loader, self.device
        )
