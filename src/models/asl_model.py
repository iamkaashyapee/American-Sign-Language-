"""
ASL Sign Language Classification Model Architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional


class ASLNet(nn.Module):
    """
    Custom CNN architecture for ASL sign language classification.
    """
    
    def __init__(self, num_classes: int = 29, dropout_rate: float = 0.5):
        super(ASLNet, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Pooling layer
        self.pool = nn.MaxPool2d(2, 2)
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Fully connected layers
        self.fc1 = nn.Linear(256, 512)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # Convolutional layers with batch normalization and ReLU
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        
        # Global average pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x


class ASLResNet(nn.Module):
    """
    ResNet-based architecture for ASL classification with transfer learning.
    """
    
    def __init__(self, num_classes: int = 29, pretrained: bool = True, 
                 dropout_rate: float = 0.5):
        super(ASLResNet, self).__init__()
        
        # Load pretrained ResNet18
        self.backbone = models.resnet18(pretrained=pretrained)
        
        # Remove the original classifier
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Add custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class ASLEfficientNet(nn.Module):
    """
    EfficientNet-based architecture for ASL classification.
    """
    
    def __init__(self, num_classes: int = 29, pretrained: bool = True,
                 dropout_rate: float = 0.3):
        super(ASLEfficientNet, self).__init__()
        
        # Load pretrained EfficientNet-B0
        self.backbone = models.efficientnet_b0(pretrained=pretrained)
        
        # Get the number of features from the classifier
        num_features = self.backbone.classifier[1].in_features
        
        # Replace the classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)


def create_model(model_name: str = 'resnet', num_classes: int = 29, 
                pretrained: bool = True, dropout_rate: float = 0.5) -> nn.Module:
    """
    Create a model based on the specified architecture.
    
    Args:
        model_name (str): Model architecture ('custom', 'resnet', 'efficientnet')
        num_classes (int): Number of output classes
        pretrained (bool): Whether to use pretrained weights
        dropout_rate (float): Dropout rate for regularization
    
    Returns:
        nn.Module: The created model
    """
    if model_name.lower() == 'custom':
        model = ASLNet(num_classes=num_classes, dropout_rate=dropout_rate)
    elif model_name.lower() == 'resnet':
        model = ASLResNet(num_classes=num_classes, pretrained=pretrained, 
                         dropout_rate=dropout_rate)
    elif model_name.lower() == 'efficientnet':
        model = ASLEfficientNet(num_classes=num_classes, pretrained=pretrained,
                               dropout_rate=dropout_rate)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def initialize_weights(model: nn.Module):
    """Initialize model weights using Xavier initialization."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)
