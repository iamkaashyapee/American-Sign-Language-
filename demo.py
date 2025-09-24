"""
Demo script for ASL sign language classification.
This script provides a quick demonstration of the system capabilities.
"""

import sys
import os
sys.path.append('src')

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Import our modules
from data.dataset import ASLDataset, create_data_loaders, get_class_names, get_transforms
from models.asl_model import create_model
from training.trainer import get_device
from utils.evaluation import ASLEvaluator


def demo_dataset_exploration(data_dir):
    """Demonstrate dataset exploration."""
    print("=" * 60)
    print("DATASET EXPLORATION DEMO")
    print("=" * 60)
    
    if not os.path.exists(data_dir):
        print(f"Dataset not found at: {data_dir}")
        print("Please run: python setup_data.py --data_dir data/asl_dataset")
        return False
    
    # Get class names
    class_names = get_class_names()
    print(f"Number of classes: {len(class_names)}")
    print(f"Classes: {class_names}")
    
    # Create datasets
    train_dataset = ASLDataset(data_dir, split='train')
    test_dataset = ASLDataset(data_dir, split='test')
    
    print(f"\nDataset sizes:")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Get class distribution
    train_dist = train_dataset.get_class_distribution()
    test_dist = test_dataset.get_class_distribution()
    
    print(f"\nClass distribution (first 10 classes):")
    for i, class_name in enumerate(class_names[:10]):
        train_count = train_dist.get(class_name, 0)
        test_count = test_dist.get(class_name, 0)
        print(f"{class_name}: {train_count} train, {test_count} test")
    
    return True


def demo_model_creation():
    """Demonstrate model creation."""
    print("\n" + "=" * 60)
    print("MODEL CREATION DEMO")
    print("=" * 60)
    
    device = get_device()
    num_classes = len(get_class_names())
    
    # Create different model architectures
    models_info = {}
    
    for model_name in ['custom', 'resnet', 'efficientnet']:
        try:
            model = create_model(model_name, num_classes, pretrained=False)
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            models_info[model_name] = {
                'model': model,
                'parameters': total_params
            }
            print(f"{model_name.upper()} Model:")
            print(f"  Parameters: {total_params:,}")
            print(f"  Architecture: {model.__class__.__name__}")
            print()
        except Exception as e:
            print(f"Error creating {model_name} model: {e}")
    
    return models_info


def demo_training(data_dir, models_info):
    """Demonstrate training process."""
    print("=" * 60)
    print("TRAINING DEMO")
    print("=" * 60)
    
    if not os.path.exists(data_dir):
        print(f"Dataset not found at: {data_dir}")
        return None
    
    device = get_device()
    
    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        data_dir, batch_size=16, image_size=224, num_workers=2
    )
    
    # Use custom model for demo
    if 'custom' in models_info:
        model = models_info['custom']['model']
        model = model.to(device)
        
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        print("Starting quick training demo (3 epochs)...")
        print("Note: This is just a demonstration. For full training, use train.py")
        
        # Simple training loop for demo
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        model.train()
        for epoch in range(3):
            running_loss = 0.0
            correct = 0
            total = 0
            
            for batch_idx, (data, target) in enumerate(train_loader):
                if batch_idx >= 10:  # Limit to 10 batches for demo
                    break
                
                data, target = data.to(device), target.to(device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
            
            avg_loss = running_loss / min(10, len(train_loader))
            accuracy = 100. * correct / total
            
            print(f'Epoch {epoch+1}: Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')
        
        return model
    else:
        print("Custom model not available for training demo")
        return None


def demo_evaluation(model, data_dir):
    """Demonstrate model evaluation."""
    print("\n" + "=" * 60)
    print("EVALUATION DEMO")
    print("=" * 60)
    
    if model is None:
        print("No trained model available for evaluation")
        return
    
    device = get_device()
    
    # Create test data loader
    _, test_loader = create_data_loaders(
        data_dir, batch_size=32, image_size=224, num_workers=2
    )
    
    # Evaluate model
    evaluator = ASLEvaluator(model, device, get_class_names())
    results = evaluator.evaluate(test_loader)
    
    print(f"Evaluation Results:")
    print(f"Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    
    # Top-k accuracy
    top_3_acc = evaluator.get_top_k_accuracy(results['probabilities'], results['targets'], k=3)
    top_5_acc = evaluator.get_top_k_accuracy(results['probabilities'], results['targets'], k=5)
    
    print(f"Top-3 Accuracy: {top_3_acc:.4f} ({top_3_acc*100:.2f}%)")
    print(f"Top-5 Accuracy: {top_5_acc:.4f} ({top_5_acc*100:.2f}%)")
    
    return results


def demo_inference(model, data_dir):
    """Demonstrate inference on sample images."""
    print("\n" + "=" * 60)
    print("INFERENCE DEMO")
    print("=" * 60)
    
    if model is None:
        print("No trained model available for inference")
        return
    
    device = get_device()
    class_names = get_class_names()
    
    # Find sample images
    sample_classes = ['A', 'B', 'C']
    
    for class_name in sample_classes:
        sample_dir = os.path.join(data_dir, 'test', class_name)
        if os.path.exists(sample_dir):
            images = [f for f in os.listdir(sample_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if images:
                sample_path = os.path.join(sample_dir, images[0])
                
                # Predict
                model.eval()
                with torch.no_grad():
                    # Load and preprocess image
                    image = Image.open(sample_path).convert('RGB')
                    transform = get_transforms(224, is_training=False)
                    image_tensor = transform(image).unsqueeze(0).to(device)
                    
                    # Predict
                    outputs = model(image_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    _, predicted = torch.max(outputs, 1)
                    
                    # Get top 3 predictions
                    top_probs, top_indices = torch.topk(probabilities, 3, dim=1)
                    
                    print(f"\nSample Image: {class_name}")
                    print(f"True Class: {class_name}")
                    print("Top 3 Predictions:")
                    for i, (prob, idx) in enumerate(zip(top_probs[0], top_indices[0])):
                        print(f"  {i+1}. {class_names[idx.item()]}: {prob.item():.4f} ({prob.item()*100:.2f}%)")
                
                break  # Only show one example for demo


def main():
    """Main demo function."""
    print("ASL Sign Language Classification System - Demo")
    print("=" * 60)
    
    data_dir = 'data/asl_dataset'
    
    # 1. Dataset exploration
    if not demo_dataset_exploration(data_dir):
        return
    
    # 2. Model creation
    models_info = demo_model_creation()
    
    # 3. Training demo
    model = demo_training(data_dir, models_info)
    
    # 4. Evaluation demo
    results = demo_evaluation(model, data_dir)
    
    # 5. Inference demo
    demo_inference(model, data_dir)
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETED")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Download the full dataset: python setup_data.py --data_dir data/asl_dataset")
    print("2. Train with more epochs: python train.py --data_dir data/asl_dataset --epochs 50")
    print("3. Evaluate trained model: python evaluate.py --model_path models/best_model.pth")
    print("4. Predict single image: python predict.py --model_path models/best_model.pth --image_path path/to/image.jpg")


if __name__ == '__main__':
    main()
