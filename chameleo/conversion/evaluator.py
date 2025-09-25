"""
Evaluation utilities for conversion modeling.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, log_loss
from sklearn.metrics import precision_score, recall_score, f1_score


class ConversionEvaluator:
    """
    Evaluation utilities for conversion prediction models.
    """
    
    def __init__(self):
        self.metrics = {}
    
    def evaluate_conversion_model(self, 
                                 model: torch.nn.Module,
                                 data_loader: torch.utils.data.DataLoader,
                                 device: torch.device) -> Dict[str, float]:
        """
        Evaluate a conversion model on a dataset.
        
        Args:
            model: The conversion model to evaluate
            data_loader: DataLoader containing test data
            device: Device to run evaluation on
            
        Returns:
            Dictionary of evaluation metrics
        """
        model.eval()
        all_predictions = []
        all_targets = []
        all_user_embeddings = []
        all_content_embeddings = []
        
        with torch.no_grad():
            for batch in data_loader:
                user_features, content_features, targets = batch
                
                # Move to device
                user_features = {k: v.to(device) for k, v in user_features.items()}
                content_features = {k: v.to(device) for k, v in content_features.items()}
                targets = targets.to(device)
                
                # Get predictions
                predictions = model(user_features, content_features)
                
                # Get embeddings for analysis
                user_emb = model.get_user_embedding(user_features)
                content_emb = model.get_content_embedding(content_features)
                
                all_predictions.append(predictions.cpu())
                all_targets.append(targets.cpu())
                all_user_embeddings.append(user_emb.cpu())
                all_content_embeddings.append(content_emb.cpu())
        
        # Concatenate all results
        predictions = torch.cat(all_predictions, dim=0).squeeze()
        targets = torch.cat(all_targets, dim=0).squeeze()
        user_embeddings = torch.cat(all_user_embeddings, dim=0)
        content_embeddings = torch.cat(all_content_embeddings, dim=0)
        
        # Convert to numpy for sklearn metrics
        pred_np = predictions.numpy()
        target_np = targets.numpy()
        
        # Compute metrics
        metrics = {}
        
        # Basic classification metrics
        pred_binary = (pred_np > 0.5).astype(int)
        target_binary = target_np.astype(int)
        
        metrics['accuracy'] = (pred_binary == target_binary).mean()
        metrics['precision'] = precision_score(target_binary, pred_binary, zero_division=0)
        metrics['recall'] = recall_score(target_binary, pred_binary, zero_division=0)
        metrics['f1_score'] = f1_score(target_binary, pred_binary, zero_division=0)
        
        # AUC metrics
        if len(np.unique(target_binary)) > 1:  # Only compute if both classes present
            metrics['auc_roc'] = roc_auc_score(target_binary, pred_np)
            
            # Precision-Recall AUC
            precision_vals, recall_vals, _ = precision_recall_curve(target_binary, pred_np)
            metrics['auc_pr'] = auc(recall_vals, precision_vals)
        else:
            metrics['auc_roc'] = 0.0
            metrics['auc_pr'] = 0.0
        
        # Log loss
        metrics['log_loss'] = log_loss(target_binary, pred_np)
        
        # Conversion-specific metrics
        metrics.update(self._compute_conversion_metrics(pred_np, target_binary))
        
        # Embedding quality metrics
        metrics.update(self._compute_embedding_metrics(user_embeddings, content_embeddings, target_binary))
        
        return metrics
    
    def _compute_conversion_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """Compute conversion-specific metrics."""
        metrics = {}
        
        # Conversion rate in predictions vs actual
        pred_conversion_rate = (predictions > 0.5).mean()
        actual_conversion_rate = targets.mean()
        metrics['conversion_rate_ratio'] = pred_conversion_rate / (actual_conversion_rate + 1e-8)
        
        # Top-K conversion metrics
        for k in [10, 50, 100]:
            if len(predictions) >= k:
                top_k_indices = np.argsort(predictions)[-k:]
                top_k_conversions = targets[top_k_indices].sum()
                metrics[f'conversions_at_{k}'] = top_k_conversions
                metrics[f'conversion_rate_at_{k}'] = top_k_conversions / k
        
        # Calibration metrics
        metrics.update(self._compute_calibration_metrics(predictions, targets))
        
        return metrics
    
    def _compute_calibration_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """Compute calibration metrics for conversion predictions."""
        metrics = {}
        
        # Brier score (mean squared error)
        metrics['brier_score'] = np.mean((predictions - targets) ** 2)
        
        # Expected Calibration Error (ECE)
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (predictions > bin_lower) & (predictions <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = targets[in_bin].mean()
                avg_confidence_in_bin = predictions[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        metrics['expected_calibration_error'] = ece
        
        return metrics
    
    def _compute_embedding_metrics(self, 
                                  user_embeddings: torch.Tensor, 
                                  content_embeddings: torch.Tensor, 
                                  targets: np.ndarray) -> Dict[str, float]:
        """Compute embedding quality metrics."""
        metrics = {}
        
        # Convert to numpy
        user_emb_np = user_embeddings.numpy()
        content_emb_np = content_embeddings.numpy()
        
        # Compute cosine similarities
        similarities = np.sum(user_emb_np * content_emb_np, axis=1) / (
            np.linalg.norm(user_emb_np, axis=1) * np.linalg.norm(content_emb_np, axis=1) + 1e-8
        )
        
        # Similarity distribution for positive vs negative samples
        pos_similarities = similarities[targets == 1]
        neg_similarities = similarities[targets == 0]
        
        if len(pos_similarities) > 0 and len(neg_similarities) > 0:
            metrics['avg_similarity_positive'] = pos_similarities.mean()
            metrics['avg_similarity_negative'] = neg_similarities.mean()
            metrics['similarity_separation'] = pos_similarities.mean() - neg_similarities.mean()
        
        # Embedding norm statistics
        metrics['user_embedding_norm_mean'] = np.linalg.norm(user_emb_np, axis=1).mean()
        metrics['content_embedding_norm_mean'] = np.linalg.norm(content_emb_np, axis=1).mean()
        
        return metrics
    
    def compute_ranking_metrics(self, 
                               user_embeddings: torch.Tensor,
                               content_embeddings: torch.Tensor,
                               user_ids: List[int],
                               content_ids: List[int],
                               relevance_scores: torch.Tensor,
                               k: int = 10) -> Dict[str, float]:
        """
        Compute ranking metrics for two-tower models.
        
        Args:
            user_embeddings: User embeddings (n_samples, embed_dim)
            content_embeddings: Content embeddings (n_samples, embed_dim)
            user_ids: List of user IDs
            content_ids: List of content IDs
            relevance_scores: Ground truth relevance scores (n_samples,)
            k: Number of items to retrieve
            
        Returns:
            Dictionary of ranking metrics
        """
        # Convert to numpy
        user_emb_np = user_embeddings.numpy()
        content_emb_np = content_embeddings.numpy()
        relevance_np = relevance_scores.numpy()
        
        # Group by user
        user_to_indices = {}
        for i, user_id in enumerate(user_ids):
            if user_id not in user_to_indices:
                user_to_indices[user_id] = []
            user_to_indices[user_id].append(i)
        
        # Compute metrics per user
        user_metrics = []
        
        for user_id, indices in user_to_indices.items():
            if len(indices) < 2:  # Skip users with too few interactions
                continue
            
            user_emb = user_emb_np[indices[0]]  # Use first embedding for this user
            user_content_embs = content_emb_np[indices]
            user_relevance = relevance_np[indices]
            
            # Compute similarities
            similarities = np.sum(user_emb * user_content_embs, axis=1) / (
                np.linalg.norm(user_emb) * np.linalg.norm(user_content_embs, axis=1) + 1e-8
            )
            
            # Get top-k indices
            top_k_indices = np.argsort(similarities)[-k:]
            
            # Compute precision@k
            precision = np.sum(user_relevance[top_k_indices] > 0.5) / k
            
            # Compute recall@k
            total_relevant = np.sum(user_relevance > 0.5)
            if total_relevant > 0:
                recall = np.sum(user_relevance[top_k_indices] > 0.5) / total_relevant
            else:
                recall = 0.0
            
            user_metrics.append({
                'precision_at_k': precision,
                'recall_at_k': recall,
                'avg_relevance': np.mean(user_relevance[top_k_indices])
            })
        
        # Aggregate metrics
        if not user_metrics:
            return {'precision_at_k': 0.0, 'recall_at_k': 0.0, 'avg_relevance': 0.0}
        
        aggregated = {}
        for key in user_metrics[0].keys():
            aggregated[key] = np.mean([m[key] for m in user_metrics])
        
        return aggregated
