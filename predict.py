"""
Inference script for ASL sign language classification.
"""

import argparse
import os
import sys
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

# Add src to path
sys.path.append('src')

from data.dataset import get_transforms, get_class_names
from models.asl_model import create_model
from training.trainer import get_device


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
        pretrained=False  # Don't need pretrained weights for inference
    )
    
    # Load model state
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, class_names


def preprocess_image(image_path: str, image_size: int = 224) -> torch.Tensor:
    """
    Preprocess an image for inference.
    
    Args:
        image_path: Path to the image file
        image_size: Target image size
        
    Returns:
        torch.Tensor: Preprocessed image tensor
    """
    # Load image
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        raise ValueError(f"Error loading image {image_path}: {e}")
    
    # Get validation transforms (no augmentation)
    transform = get_transforms(image_size, is_training=False)
    
    # Apply transforms and add batch dimension
    image_tensor = transform(image).unsqueeze(0)
    
    return image_tensor


def predict_single_image(model: nn.Module, image_tensor: torch.Tensor, 
                        class_names: list, device: torch.device, 
                        top_k: int = 5) -> dict:
    """
    Predict the class of a single image.
    
    Args:
        model: Trained model
        image_tensor: Preprocessed image tensor
        class_names: List of class names
        device: Device to run inference on
        top_k: Number of top predictions to return
        
    Returns:
        dict: Prediction results
    """
    model.eval()
    
    with torch.no_grad():
        # Move image to device
        image_tensor = image_tensor.to(device)
        
        # Forward pass
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        
        # Get top-k predictions
        top_probs, top_indices = torch.topk(probabilities, top_k, dim=1)
        
        # Convert to numpy
        top_probs = top_probs.cpu().numpy()[0]
        top_indices = top_indices.cpu().numpy()[0]
        
        # Create results
        results = {
            'predictions': [],
            'probabilities': top_probs.tolist()
        }
        
        for i, (prob, idx) in enumerate(zip(top_probs, top_indices)):
            results['predictions'].append({
                'rank': i + 1,
                'class': class_names[idx],
                'probability': float(prob)
            })
    
    return results


def predict_batch(model: nn.Module, image_tensors: torch.Tensor,
                 class_names: list, device: torch.device) -> list:
    """
    Predict classes for a batch of images.
    
    Args:
        model: Trained model
        image_tensors: Batch of preprocessed image tensors
        class_names: List of class names
        device: Device to run inference on
        
    Returns:
        list: List of prediction results for each image
    """
    model.eval()
    
    with torch.no_grad():
        # Move images to device
        image_tensors = image_tensors.to(device)
        
        # Forward pass
        outputs = model(image_tensors)
        probabilities = torch.softmax(outputs, dim=1)
        
        # Get predictions
        _, predicted = torch.max(outputs, 1)
        
        # Convert to numpy
        predicted = predicted.cpu().numpy()
        probabilities = probabilities.cpu().numpy()
        
        # Create results
        results = []
        for i, (pred, probs) in enumerate(zip(predicted, probabilities)):
            results.append({
                'image_index': i,
                'predicted_class': class_names[pred],
                'confidence': float(probs[pred]),
                'all_probabilities': {
                    class_names[j]: float(prob) for j, prob in enumerate(probs)
                }
            })
    
    return results


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='ASL Sign Language Classification Inference')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to the trained model file')
    parser.add_argument('--image_path', type=str, required=True,
                       help='Path to the input image or directory of images')
    parser.add_argument('--model_name', type=str, default='resnet',
                       choices=['custom', 'resnet', 'efficientnet'],
                       help='Model architecture used for training')
    parser.add_argument('--image_size', type=int, default=224,
                       help='Image size for preprocessing')
    parser.add_argument('--top_k', type=int, default=5,
                       help='Number of top predictions to show')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for batch inference')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Path to save prediction results')
    
    args = parser.parse_args()
    
    # Check if model file exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model file {args.model_path} does not exist!")
        return
    
    # Get device
    device = get_device()
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    model, class_names = load_model(args.model_path, device, args.model_name)
    print(f"Model loaded successfully!")
    print(f"Number of classes: {len(class_names)}")
    
    # Check if input is a single image or directory
    if os.path.isfile(args.image_path):
        # Single image prediction
        print(f"Processing single image: {args.image_path}")
        
        # Preprocess image
        image_tensor = preprocess_image(args.image_path, args.image_size)
        
        # Predict
        results = predict_single_image(model, image_tensor, class_names, device, args.top_k)
        
        # Display results
        print(f"\nPrediction Results:")
        print(f"Image: {args.image_path}")
        print("-" * 50)
        
        for pred in results['predictions']:
            print(f"{pred['rank']}. {pred['class']}: {pred['probability']:.4f} ({pred['probability']*100:.2f}%)")
        
        # Save results if requested
        if args.output_file:
            import json
            with open(args.output_file, 'w') as f:
                json.dump({
                    'image_path': args.image_path,
                    'predictions': results['predictions']
                }, f, indent=2)
            print(f"\nResults saved to {args.output_file}")
    
    elif os.path.isdir(args.image_path):
        # Batch prediction for directory
        print(f"Processing images in directory: {args.image_path}")
        
        # Get all image files
        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
        image_files = []
        
        for file in os.listdir(args.image_path):
            if file.lower().endswith(image_extensions):
                image_files.append(os.path.join(args.image_path, file))
        
        if not image_files:
            print("No image files found in the directory!")
            return
        
        print(f"Found {len(image_files)} images")
        
        # Process images in batches
        all_results = []
        
        for i in range(0, len(image_files), args.batch_size):
            batch_files = image_files[i:i + args.batch_size]
            batch_tensors = []
            
            # Preprocess batch
            for file_path in batch_files:
                try:
                    image_tensor = preprocess_image(file_path, args.image_size)
                    batch_tensors.append(image_tensor)
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")
                    continue
            
            if batch_tensors:
                # Stack tensors
                batch_tensor = torch.cat(batch_tensors, dim=0)
                
                # Predict batch
                batch_results = predict_batch(model, batch_tensor, class_names, device)
                
                # Add file paths to results
                for j, result in enumerate(batch_results):
                    result['image_path'] = batch_files[j]
                    all_results.append(result)
        
        # Display results
        print(f"\nBatch Prediction Results:")
        print("=" * 80)
        
        for result in all_results:
            print(f"Image: {os.path.basename(result['image_path'])}")
            print(f"Predicted: {result['predicted_class']} (Confidence: {result['confidence']:.4f})")
            print("-" * 40)
        
        # Save results if requested
        if args.output_file:
            import json
            with open(args.output_file, 'w') as f:
                json.dump(all_results, f, indent=2)
            print(f"\nResults saved to {args.output_file}")
    
    else:
        print(f"Error: {args.image_path} is not a valid file or directory!")
        return


if __name__ == '__main__':
    main()
