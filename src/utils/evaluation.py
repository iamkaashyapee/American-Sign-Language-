"""
Evaluation utilities for ASL sign language classification.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional
import os


class ASLEvaluator:
    """
    Evaluator class for ASL sign language classification models.
    """
    
    def __init__(self, model: nn.Module, device: torch.device, 
                 class_names: List[str]):
        self.model = model
        self.device = device
        self.class_names = class_names
        self.num_classes = len(class_names)
    
    def evaluate(self, test_loader: DataLoader) -> Dict:
        """
        Evaluate the model on test data.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dict: Evaluation results
        """
        self.model.eval()
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # Forward pass
                output = self.model(data)
                probabilities = torch.softmax(output, dim=1)
                _, predicted = torch.max(output, 1)
                
                # Store results
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        accuracy = accuracy_score(all_targets, all_predictions)
        
        # Classification report
        report = classification_report(
            all_targets, all_predictions, 
            target_names=self.class_names, 
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(all_targets, all_predictions)
        
        return {
            'accuracy': accuracy,
            'predictions': all_predictions,
            'targets': all_targets,
            'probabilities': all_probabilities,
            'classification_report': report,
            'confusion_matrix': cm
        }
    
    def plot_confusion_matrix(self, cm: np.ndarray, save_path: Optional[str] = None,
                            figsize: Tuple[int, int] = (12, 10)):
        """
        Plot confusion matrix.
        
        Args:
            cm: Confusion matrix
            save_path: Path to save the plot
            figsize: Figure size
        """
        plt.figure(figsize=figsize)
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Create heatmap
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names)
        
        plt.title('Normalized Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_class_accuracy(self, report: Dict, save_path: Optional[str] = None,
                          figsize: Tuple[int, int] = (12, 8)):
        """
        Plot per-class accuracy.
        
        Args:
            report: Classification report
            save_path: Path to save the plot
            figsize: Figure size
        """
        # Extract per-class metrics
        classes = []
        precisions = []
        recalls = []
        f1_scores = []
        
        for class_name in self.class_names:
            if class_name in report:
                classes.append(class_name)
                precisions.append(report[class_name]['precision'])
                recalls.append(report[class_name]['recall'])
                f1_scores.append(report[class_name]['f1-score'])
        
        # Create subplots
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=figsize, sharex=True)
        
        # Precision
        ax1.bar(classes, precisions, color='skyblue', alpha=0.7)
        ax1.set_ylabel('Precision')
        ax1.set_title('Per-Class Precision')
        ax1.set_ylim(0, 1)
        ax1.tick_params(axis='x', rotation=45)
        
        # Recall
        ax2.bar(classes, recalls, color='lightgreen', alpha=0.7)
        ax2.set_ylabel('Recall')
        ax2.set_title('Per-Class Recall')
        ax2.set_ylim(0, 1)
        ax2.tick_params(axis='x', rotation=45)
        
        # F1-Score
        ax3.bar(classes, f1_scores, color='lightcoral', alpha=0.7)
        ax3.set_ylabel('F1-Score')
        ax3.set_xlabel('Class')
        ax3.set_title('Per-Class F1-Score')
        ax3.set_ylim(0, 1)
        ax3.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Class accuracy plot saved to {save_path}")
        
        plt.show()
    
    def get_top_k_accuracy(self, probabilities: np.ndarray, targets: np.ndarray, 
                          k: int = 5) -> float:
        """
        Calculate top-k accuracy.
        
        Args:
            probabilities: Prediction probabilities
            targets: True labels
            k: Number of top predictions to consider
            
        Returns:
            float: Top-k accuracy
        """
        top_k_predictions = np.argsort(probabilities, axis=1)[:, -k:]
        correct = 0
        
        for i, target in enumerate(targets):
            if target in top_k_predictions[i]:
                correct += 1
        
        return correct / len(targets)
    
    def analyze_predictions(self, predictions: np.ndarray, targets: np.ndarray,
                          probabilities: np.ndarray) -> Dict:
        """
        Analyze prediction results in detail.
        
        Args:
            predictions: Model predictions
            targets: True labels
            probabilities: Prediction probabilities
            
        Returns:
            Dict: Analysis results
        """
        # Overall accuracy
        accuracy = accuracy_score(targets, predictions)
        
        # Top-k accuracies
        top_3_acc = self.get_top_k_accuracy(probabilities, targets, k=3)
        top_5_acc = self.get_top_k_accuracy(probabilities, targets, k=5)
        
        # Confidence analysis
        max_probs = np.max(probabilities, axis=1)
        avg_confidence = np.mean(max_probs)
        
        # Correct vs incorrect predictions
        correct_mask = predictions == targets
        correct_confidences = max_probs[correct_mask]
        incorrect_confidences = max_probs[~correct_mask]
        
        # Per-class analysis
        class_analysis = {}
        for i, class_name in enumerate(self.class_names):
            class_mask = targets == i
            if np.sum(class_mask) > 0:
                class_accuracy = accuracy_score(targets[class_mask], predictions[class_mask])
                class_confidence = np.mean(max_probs[class_mask])
                class_analysis[class_name] = {
                    'accuracy': class_accuracy,
                    'confidence': class_confidence,
                    'count': np.sum(class_mask)
                }
        
        return {
            'overall_accuracy': accuracy,
            'top_3_accuracy': top_3_acc,
            'top_5_accuracy': top_5_acc,
            'average_confidence': avg_confidence,
            'correct_confidence': np.mean(correct_confidences) if len(correct_confidences) > 0 else 0,
            'incorrect_confidence': np.mean(incorrect_confidences) if len(incorrect_confidences) > 0 else 0,
            'class_analysis': class_analysis
        }
    
    def save_evaluation_report(self, results: Dict, save_path: str):
        """
        Save evaluation results to a text file.
        
        Args:
            results: Evaluation results
            save_path: Path to save the report
        """
        with open(save_path, 'w') as f:
            f.write("ASL Sign Language Classification - Evaluation Report\n")
            f.write("=" * 60 + "\n\n")
            
            # Overall metrics
            f.write(f"Overall Accuracy: {results['accuracy']:.4f}\n")
            f.write(f"Top-3 Accuracy: {results.get('top_3_accuracy', 'N/A'):.4f}\n")
            f.write(f"Top-5 Accuracy: {results.get('top_5_accuracy', 'N/A'):.4f}\n\n")
            
            # Classification report
            if 'classification_report' in results:
                f.write("Classification Report:\n")
                f.write("-" * 30 + "\n")
                report = results['classification_report']
                
                for class_name in self.class_names:
                    if class_name in report:
                        metrics = report[class_name]
                        f.write(f"{class_name}:\n")
                        f.write(f"  Precision: {metrics['precision']:.4f}\n")
                        f.write(f"  Recall: {metrics['recall']:.4f}\n")
                        f.write(f"  F1-Score: {metrics['f1-score']:.4f}\n")
                        f.write(f"  Support: {metrics['support']}\n\n")
        
        print(f"Evaluation report saved to {save_path}")


def plot_training_history(history: Dict, save_path: Optional[str] = None,
                         figsize: Tuple[int, int] = (15, 5)):
    """
    Plot training history (loss and accuracy curves).
    
    Args:
        history: Training history dictionary
        save_path: Path to save the plot
        figsize: Figure size
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # Loss plot
    ax1.plot(epochs, history['train_losses'], 'b-', label='Training Loss')
    ax1.plot(epochs, history['val_losses'], 'r-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_accuracies'], 'b-', label='Training Accuracy')
    ax2.plot(epochs, history['val_accuracies'], 'r-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    plt.show()
