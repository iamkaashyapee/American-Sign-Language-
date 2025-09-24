"""
Training script for ASL sign language classification.
"""

import argparse
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add src to path
sys.path.append('src')

from data.dataset import create_data_loaders, get_class_names
from models.asl_model import create_model
from training.trainer import ASLTrainer, get_device
from utils.evaluation import ASLEvaluator, plot_training_history


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train ASL Sign Language Classification Model')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='data/asl_dataset',
                       help='Path to the dataset directory')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--image_size', type=int, default=224,
                       help='Image size for training')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of worker processes for data loading')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='resnet',
                       choices=['custom', 'resnet', 'efficientnet'],
                       help='Model architecture to use')
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='Use pretrained weights')
    parser.add_argument('--dropout_rate', type=float, default=0.5,
                       help='Dropout rate for regularization')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay for regularization')
    parser.add_argument('--scheduler_step', type=int, default=10,
                       help='Step size for learning rate scheduler')
    parser.add_argument('--scheduler_gamma', type=float, default=0.1,
                       help='Gamma for learning rate scheduler')
    
    # Output arguments
    parser.add_argument('--save_dir', type=str, default='models',
                       help='Directory to save models')
    parser.add_argument('--log_dir', type=str, default='logs',
                       help='Directory to save logs')
    parser.add_argument('--eval_only', action='store_true',
                       help='Only evaluate existing model')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to model for evaluation')
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Check if data directory exists
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory {args.data_dir} does not exist!")
        print("Please download the ASL dataset and place it in the correct directory.")
        return
    
    # Get device
    device = get_device()
    
    # Get class names
    class_names = get_class_names()
    num_classes = len(class_names)
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {class_names}")
    
    # Create model
    model = create_model(
        model_name=args.model,
        num_classes=num_classes,
        pretrained=args.pretrained,
        dropout_rate=args.dropout_rate
    )
    model = model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model}")
    print(f"Total trainable parameters: {total_params:,}")
    
    # Create trainer
    trainer = ASLTrainer(model, device, args.save_dir, args.log_dir)
    
    if args.eval_only:
        # Evaluation only mode
        if args.model_path is None:
            print("Error: --model_path is required for evaluation mode")
            return
        
        if not os.path.exists(args.model_path):
            print(f"Error: Model file {args.model_path} does not exist!")
            return
        
        # Load model
        trainer.load_model(args.model_path)
        
        # Create data loaders
        _, test_loader = create_data_loaders(
            args.data_dir, args.batch_size, args.image_size, args.num_workers
        )
        
        # Evaluate model
        evaluator = ASLEvaluator(model, device, class_names)
        results = evaluator.evaluate(test_loader)
        
        print(f"\nEvaluation Results:")
        print(f"Accuracy: {results['accuracy']:.4f}")
        
        # Save evaluation report
        report_path = os.path.join(args.save_dir, 'evaluation_report.txt')
        evaluator.save_evaluation_report(results, report_path)
        
        # Plot confusion matrix
        cm_path = os.path.join(args.save_dir, 'confusion_matrix.png')
        evaluator.plot_confusion_matrix(results['confusion_matrix'], cm_path)
        
        # Plot class accuracy
        acc_path = os.path.join(args.save_dir, 'class_accuracy.png')
        evaluator.plot_class_accuracy(results['classification_report'], acc_path)
        
    else:
        # Training mode
        # Create data loaders
        train_loader, val_loader = create_data_loaders(
            args.data_dir, args.batch_size, args.image_size, args.num_workers
        )
        
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        
        # Train model
        history = trainer.train(
            train_loader, val_loader,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            scheduler_step=args.scheduler_step,
            scheduler_gamma=args.scheduler_gamma
        )
        
        # Plot training history
        history_path = os.path.join(args.save_dir, 'training_history.png')
        plot_training_history(history, history_path)
        
        # Evaluate on test set
        print("\nEvaluating on test set...")
        evaluator = ASLEvaluator(model, device, class_names)
        results = evaluator.evaluate(val_loader)
        
        print(f"Test Accuracy: {results['accuracy']:.4f}")
        
        # Save evaluation report
        report_path = os.path.join(args.save_dir, 'evaluation_report.txt')
        evaluator.save_evaluation_report(results, report_path)
        
        # Plot confusion matrix
        cm_path = os.path.join(args.save_dir, 'confusion_matrix.png')
        evaluator.plot_confusion_matrix(results['confusion_matrix'], cm_path)
        
        # Plot class accuracy
        acc_path = os.path.join(args.save_dir, 'class_accuracy.png')
        evaluator.plot_class_accuracy(results['classification_report'], acc_path)


if __name__ == '__main__':
    main()
