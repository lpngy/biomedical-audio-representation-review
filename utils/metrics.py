"""
Evaluation metrics for biomedical audio classification.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report,
    balanced_accuracy_score
)
from typing import Dict, Optional, List


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                    y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute classification metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='macro', zero_division=0),
    }
    
    # AUC-ROC for multi-class (one-vs-rest)
    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            n_classes = y_prob.shape[1]
            if n_classes == 2:
                metrics['auc_roc'] = roc_auc_score(y_true, y_prob[:, 1])
            else:
                metrics['auc_roc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
        except ValueError:
            pass
    
    return metrics


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray, 
                                 class_names: Optional[List[str]] = None):
    """Print detailed classification report."""
    target_names = class_names if class_names else None
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print(f"\nClassification Report:")
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)
