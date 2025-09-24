"""
Evaluation script for ASL sign language classification.
"""

import argparse
import os
import sys
import torch
import torch.nn as nn

# Add src to path
sys.path.append('src')

from data.dataset import create_data_loaders, get_class_names
from models.asl_model import create_model
from training.trainer import get_device
from utils.evaluation import ASLEvaluator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate ASL Sign Language Classification Model')
    
    # Model arguments
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to the trained model file')
    parser.add_argument('--model_name', type=str, default='resnet',
                       choices=['custom', 'resnet', 'efficientnet'],
                       help='Model architecture used for training')
    
    # Data arguments
    parser.add_argument('--test_dir', type=str, default='data/asl_dataset/test',
                       help='Path to the test dataset directory')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for evaluation')
    parser.add_argument('--image_size', type=int, default=224,
                       help='Image size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of worker processes for data loading')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results')
    parser.add_argument('--save_plots', action='store_true', default=True,
                       help='Save evaluation plots')
    
    return parser.parse_args()


def load_model(model_path: str, device: torch.device, model_name: str = 'resnet') -> nn.Module:
    """
    Load a trained model from disk.
    
    Args:
        model_path: Path to the model file
        device: Device to load the model on
        model_name: Model architecture name
        
    Returns:
        nn.Module: Loaded model
    """
    # Get class names and create model
    class_names = get_class_names()
    num_classes = len(class_names)
    
    model = create_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False  # Don't need pretrained weights for evaluation
    )
    
    # Load model state
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, class_names


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Check if model file exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model file {args.model_path} does not exist!")
        return
    
    # Check if test directory exists
    if not os.path.exists(args.test_dir):
        print(f"Error: Test directory {args.test_dir} does not exist!")
        return
    
    # Get device
    device = get_device()
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    model, class_names = load_model(args.model_path, device, args.model_name)
    print(f"Model loaded successfully!")
    print(f"Number of classes: {len(class_names)}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create test data loader
    print(f"Loading test data from {args.test_dir}...")
    _, test_loader = create_data_loaders(
        args.test_dir.replace('/test', ''),  # Remove /test from path
        args.batch_size, 
        args.image_size, 
        args.num_workers
    )
    
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create evaluator
    evaluator = ASLEvaluator(model, device, class_names)
    
    # Evaluate model
    print("Evaluating model...")
    results = evaluator.evaluate(test_loader)
    
    # Print results
    print(f"\nEvaluation Results:")
    print("=" * 50)
    print(f"Overall Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    
    # Calculate top-k accuracies
    top_3_acc = evaluator.get_top_k_accuracy(results['probabilities'], results['targets'], k=3)
    top_5_acc = evaluator.get_top_k_accuracy(results['probabilities'], results['targets'], k=5)
    
    print(f"Top-3 Accuracy: {top_3_acc:.4f} ({top_3_acc*100:.2f}%)")
    print(f"Top-5 Accuracy: {top_5_acc:.4f} ({top_5_acc*100:.2f}%)")
    
    # Analyze predictions
    analysis = evaluator.analyze_predictions(
        results['predictions'], 
        results['targets'], 
        results['probabilities']
    )
    
    print(f"\nConfidence Analysis:")
    print(f"Average Confidence: {analysis['average_confidence']:.4f}")
    print(f"Correct Predictions Confidence: {analysis['correct_confidence']:.4f}")
    print(f"Incorrect Predictions Confidence: {analysis['incorrect_confidence']:.4f}")
    
    # Per-class analysis
    print(f"\nPer-Class Analysis:")
    print("-" * 50)
    for class_name, metrics in analysis['class_analysis'].items():
        print(f"{class_name}: Accuracy={metrics['accuracy']:.4f}, "
              f"Confidence={metrics['confidence']:.4f}, Count={metrics['count']}")
    
    # Save evaluation report
    report_path = os.path.join(args.output_dir, 'evaluation_report.txt')
    evaluator.save_evaluation_report(results, report_path)
    
    if args.save_plots:
        # Plot confusion matrix
        cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
        evaluator.plot_confusion_matrix(results['confusion_matrix'], cm_path)
        
        # Plot class accuracy
        acc_path = os.path.join(args.output_dir, 'class_accuracy.png')
        evaluator.plot_class_accuracy(results['classification_report'], acc_path)
    
    print(f"\nEvaluation completed! Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()
