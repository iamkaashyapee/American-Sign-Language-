"""
ASL Dataset loading and preprocessing utilities.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Tuple, List, Dict, Optional


class ASLDataset(Dataset):
    """
    Custom dataset class for ASL sign language images.
    
    Args:
        data_dir (str): Path to the dataset directory
        split (str): 'train' or 'test'
        transform (transforms.Compose): Image transformations
        class_mapping (dict): Mapping from class names to indices
    """
    
    def __init__(self, data_dir: str, split: str = 'train', 
                 transform: Optional[transforms.Compose] = None,
                 class_mapping: Optional[Dict[str, int]] = None):
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        
        # Define the 29 ASL classes
        self.classes = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
            'SPACE', 'DELETE', 'NOTHING'
        ]
        
        # Create class mapping if not provided
        if class_mapping is None:
            self.class_mapping = {cls: idx for idx, cls in enumerate(self.classes)}
        else:
            self.class_mapping = class_mapping
        
        self.num_classes = len(self.classes)
        
        # Load image paths and labels
        self.image_paths, self.labels = self._load_data()
    
    def _load_data(self) -> Tuple[List[str], List[int]]:
        """Load image paths and corresponding labels."""
        image_paths = []
        labels = []
        
        split_dir = os.path.join(self.data_dir, self.split)
        
        if not os.path.exists(split_dir):
            raise ValueError(f"Split directory {split_dir} does not exist")
        
        for class_name in self.classes:
            class_dir = os.path.join(split_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"Warning: Class directory {class_dir} does not exist")
                continue
            
            # Get all image files in the class directory
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_path = os.path.join(class_dir, filename)
                    image_paths.append(image_path)
                    labels.append(self.class_mapping[class_name])
        
        return image_paths, labels
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get image and label by index."""
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get the distribution of classes in the dataset."""
        distribution = {}
        for label in self.labels:
            class_name = self.classes[label]
            distribution[class_name] = distribution.get(class_name, 0) + 1
        return distribution


def get_transforms(image_size: int = 224, is_training: bool = True) -> transforms.Compose:
    """
    Get image transformations for training or validation.
    
    Args:
        image_size (int): Target image size
        is_training (bool): Whether to apply training augmentations
    
    Returns:
        transforms.Compose: Image transformations
    """
    if is_training:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(degrees=15),
            transforms.RandomHorizontalFlip(p=0.1),  # Low probability for ASL
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    return transform


def create_data_loaders(data_dir: str, batch_size: int = 32, 
                       image_size: int = 224, num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.
    
    Args:
        data_dir (str): Path to the dataset directory
        batch_size (int): Batch size for data loaders
        image_size (int): Target image size
        num_workers (int): Number of worker processes
    
    Returns:
        Tuple[DataLoader, DataLoader]: Training and validation data loaders
    """
    # Get transformations
    train_transform = get_transforms(image_size, is_training=True)
    val_transform = get_transforms(image_size, is_training=False)
    
    # Create datasets
    train_dataset = ASLDataset(data_dir, split='train', transform=train_transform)
    val_dataset = ASLDataset(data_dir, split='test', transform=val_transform)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def get_class_names() -> List[str]:
    """Get the list of ASL class names."""
    return [
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
        'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
        'SPACE', 'DELETE', 'NOTHING'
    ]
