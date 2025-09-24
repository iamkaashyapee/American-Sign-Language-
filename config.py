"""
Configuration file for ASL Sign Language Classification System.
"""

import os
from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class DataConfig:
    """Data configuration."""
    data_dir: str = 'data/asl_dataset'
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    train_split: float = 0.8
    val_split: float = 0.2
    
    # Data augmentation
    rotation_degrees: int = 15
    horizontal_flip_prob: float = 0.1
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    color_jitter_saturation: float = 0.2
    color_jitter_hue: float = 0.1
    translate_range: tuple = (0.1, 0.1)
    scale_range: tuple = (0.9, 1.1)


@dataclass
class ModelConfig:
    """Model configuration."""
    model_name: str = 'resnet'  # 'custom', 'resnet', 'efficientnet'
    num_classes: int = 29
    pretrained: bool = True
    dropout_rate: float = 0.5
    
    # Model-specific parameters
    custom_hidden_dims: List[int] = None
    resnet_arch: str = 'resnet18'  # 'resnet18', 'resnet34', 'resnet50'
    efficientnet_arch: str = 'efficientnet_b0'  # 'efficientnet_b0', 'efficientnet_b1'


@dataclass
class TrainingConfig:
    """Training configuration."""
    epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    scheduler_step: int = 10
    scheduler_gamma: float = 0.1
    
    # Early stopping
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.001
    
    # Model saving
    save_best: bool = True
    save_frequency: int = 5  # Save every N epochs


@dataclass
class LoggingConfig:
    """Logging configuration."""
    log_dir: str = 'logs'
    save_dir: str = 'models'
    tensorboard_log_dir: str = 'logs/tensorboard'
    
    # Logging frequency
    log_frequency: int = 10  # Log every N batches
    save_frequency: int = 5  # Save every N epochs


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    test_batch_size: int = 32
    top_k_values: List[int] = None
    
    def __post_init__(self):
        if self.top_k_values is None:
            self.top_k_values = [1, 3, 5]


@dataclass
class ASLConfig:
    """Main configuration class."""
    data: DataConfig = None
    model: ModelConfig = None
    training: TrainingConfig = None
    logging: LoggingConfig = None
    evaluation: EvaluationConfig = None
    
    # ASL specific
    class_names: List[str] = None
    
    def __post_init__(self):
        if self.data is None:
            self.data = DataConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.logging is None:
            self.logging = LoggingConfig()
        if self.evaluation is None:
            self.evaluation = EvaluationConfig()
        
        if self.class_names is None:
            self.class_names = [
                'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
                'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
                'SPACE', 'DELETE', 'NOTHING'
            ]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'logging': self.logging.__dict__,
            'evaluation': self.evaluation.__dict__,
            'class_names': self.class_names
        }
    
    def save(self, filepath: str):
        """Save configuration to file."""
        import json
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'ASLConfig':
        """Load configuration from file."""
        import json
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        config = cls()
        config.data = DataConfig(**config_dict['data'])
        config.model = ModelConfig(**config_dict['model'])
        config.training = TrainingConfig(**config_dict['training'])
        config.logging = LoggingConfig(**config_dict['logging'])
        config.evaluation = EvaluationConfig(**config_dict['evaluation'])
        config.class_names = config_dict['class_names']
        
        return config


# Default configuration
DEFAULT_CONFIG = ASLConfig()

# Configuration presets
PRESETS = {
    'quick': ASLConfig(
        data=DataConfig(batch_size=16, image_size=128),
        model=ModelConfig(model_name='custom', pretrained=False),
        training=TrainingConfig(epochs=10, learning_rate=0.01),
        logging=LoggingConfig()
    ),
    
    'balanced': ASLConfig(
        data=DataConfig(batch_size=32, image_size=224),
        model=ModelConfig(model_name='resnet', pretrained=True),
        training=TrainingConfig(epochs=30, learning_rate=0.001),
        logging=LoggingConfig()
    ),
    
    'high_accuracy': ASLConfig(
        data=DataConfig(batch_size=64, image_size=224),
        model=ModelConfig(model_name='efficientnet', pretrained=True, dropout_rate=0.3),
        training=TrainingConfig(epochs=100, learning_rate=0.0005, weight_decay=1e-5),
        logging=LoggingConfig()
    )
}


def get_config(preset: str = None) -> ASLConfig:
    """
    Get configuration with optional preset.
    
    Args:
        preset: Configuration preset name ('quick', 'balanced', 'high_accuracy')
        
    Returns:
        ASLConfig: Configuration object
    """
    if preset and preset in PRESETS:
        return PRESETS[preset]
    return DEFAULT_CONFIG


def create_directories(config: ASLConfig):
    """Create necessary directories from configuration."""
    os.makedirs(config.logging.log_dir, exist_ok=True)
    os.makedirs(config.logging.save_dir, exist_ok=True)
    os.makedirs(config.logging.tensorboard_log_dir, exist_ok=True)
    os.makedirs(config.data.data_dir, exist_ok=True)
