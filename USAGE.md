# ASL Sign Language Detection System - Usage Guide

This guide provides comprehensive instructions for using the ASL sign language classification system.

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Setup

```bash
# Download and organize the ASL dataset
python setup_data.py --data_dir data/asl_dataset

# Or if you have a zip file
python setup_data.py --data_dir data/asl_dataset --zip_file path/to/dataset.zip
```

### 3. Quick Demo

```bash
# Run the demo to see the system in action
python demo.py
```

### 4. Training

```bash
# Train with default settings
python train.py --data_dir data/asl_dataset

# Train with custom parameters
python train.py --data_dir data/asl_dataset --epochs 50 --model resnet --batch_size 32
```

### 5. Evaluation

```bash
# Evaluate trained model
python evaluate.py --model_path models/best_model.pth
```

### 6. Inference

```bash
# Predict single image
python predict.py --model_path models/best_model.pth --image_path path/to/image.jpg

# Predict batch of images
python predict.py --model_path models/best_model.pth --image_path path/to/images/ --batch_size 8
```

## Detailed Usage

### Dataset Structure

The system expects the following dataset structure:

```
data/asl_dataset/
├── train/
│   ├── A/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── B/
│   ├── C/
│   ├── ...
│   ├── SPACE/
│   ├── DELETE/
│   └── NOTHING/
└── test/
    ├── A/
    ├── B/
    ├── C/
    ├── ...
    ├── SPACE/
    ├── DELETE/
    └── NOTHING/
```

### Model Architectures

The system supports three model architectures:

1. **Custom CNN** (`--model custom`): Lightweight custom architecture
2. **ResNet** (`--model resnet`): ResNet18 with transfer learning (recommended)
3. **EfficientNet** (`--model efficientnet`): EfficientNet-B0 with transfer learning

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 50 | Number of training epochs |
| `--batch_size` | 32 | Batch size for training |
| `--learning_rate` | 0.001 | Learning rate |
| `--image_size` | 224 | Input image size |
| `--model` | resnet | Model architecture |
| `--pretrained` | True | Use pretrained weights |

### Data Augmentation

The system includes comprehensive data augmentation:

- **Rotation**: ±15 degrees
- **Color Jitter**: Brightness, contrast, saturation, hue
- **Affine Transformations**: Translation and scaling
- **Horizontal Flip**: Low probability (10%) for ASL signs

### Evaluation Metrics

The system provides comprehensive evaluation:

- **Overall Accuracy**: Primary metric
- **Top-K Accuracy**: Top-3 and Top-5 accuracy
- **Per-Class Metrics**: Precision, recall, F1-score
- **Confidence Analysis**: Prediction confidence statistics
- **Confusion Matrix**: Visual representation of predictions

### Output Files

Training produces several output files:

```
models/
├── best_model.pth          # Best model based on validation accuracy
├── final_model.pth         # Final model after all epochs
└── training_history.png    # Training curves

evaluation_results/
├── evaluation_report.txt   # Detailed evaluation report
├── confusion_matrix.png    # Confusion matrix visualization
└── class_accuracy.png      # Per-class accuracy plot
```

## Advanced Usage

### Custom Configuration

Create a custom configuration file:

```python
from config import ASLConfig, DataConfig, ModelConfig, TrainingConfig

# Create custom configuration
config = ASLConfig(
    data=DataConfig(batch_size=64, image_size=256),
    model=ModelConfig(model_name='efficientnet', dropout_rate=0.3),
    training=TrainingConfig(epochs=100, learning_rate=0.0005)
)

# Save configuration
config.save('my_config.json')
```

### Transfer Learning

The system supports transfer learning with pretrained models:

```bash
# Use pretrained ResNet18
python train.py --model resnet --pretrained

# Use pretrained EfficientNet
python train.py --model efficientnet --pretrained
```

### Hyperparameter Tuning

Experiment with different hyperparameters:

```bash
# High learning rate for quick convergence
python train.py --learning_rate 0.01 --epochs 20

# Low learning rate for fine-tuning
python train.py --learning_rate 0.0001 --epochs 100

# Different batch sizes
python train.py --batch_size 16  # For limited memory
python train.py --batch_size 64  # For more stable training
```

### Model Comparison

Compare different architectures:

```bash
# Train custom model
python train.py --model custom --save_dir models/custom

# Train ResNet model
python train.py --model resnet --save_dir models/resnet

# Train EfficientNet model
python train.py --model efficientnet --save_dir models/efficientnet

# Evaluate all models
python evaluate.py --model_path models/custom/best_model.pth
python evaluate.py --model_path models/resnet/best_model.pth
python evaluate.py --model_path models/efficientnet/best_model.pth
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```bash
   # Reduce batch size
   python train.py --batch_size 16
   
   # Reduce image size
   python train.py --image_size 128
   ```

2. **Dataset Not Found**
   ```bash
   # Check dataset structure
   python setup_data.py --verify_only --data_dir data/asl_dataset
   ```

3. **Poor Performance**
   - Increase training epochs
   - Try different model architectures
   - Adjust learning rate
   - Check data augmentation settings

### Performance Tips

1. **Use GPU**: Ensure CUDA is available for faster training
2. **Batch Size**: Use largest batch size that fits in memory
3. **Data Loading**: Increase `num_workers` for faster data loading
4. **Model Selection**: ResNet18 provides good balance of speed and accuracy

## API Reference

### Core Classes

- `ASLDataset`: Dataset class for loading ASL images
- `ASLNet`: Custom CNN architecture
- `ASLResNet`: ResNet-based architecture
- `ASLEfficientNet`: EfficientNet-based architecture
- `ASLTrainer`: Training utilities
- `ASLEvaluator`: Evaluation utilities

### Key Functions

- `create_data_loaders()`: Create training and validation data loaders
- `create_model()`: Create model with specified architecture
- `get_transforms()`: Get image transformations
- `predict_single_image()`: Predict class of single image
- `evaluate_model()`: Comprehensive model evaluation

## Examples

### Basic Training Pipeline

```python
from src.data.dataset import create_data_loaders
from src.models.asl_model import create_model
from src.training.trainer import ASLTrainer, get_device

# Setup
device = get_device()
train_loader, val_loader = create_data_loaders('data/asl_dataset')
model = create_model('resnet', num_classes=29, pretrained=True)
trainer = ASLTrainer(model, device)

# Train
history = trainer.train(train_loader, val_loader, epochs=50)
```

### Custom Inference

```python
from src.data.dataset import get_transforms
from src.models.asl_model import create_model
import torch
from PIL import Image

# Load model
model = create_model('resnet', num_classes=29, pretrained=False)
model.load_state_dict(torch.load('models/best_model.pth'))
model.eval()

# Predict
image = Image.open('test_image.jpg')
transform = get_transforms(224, is_training=False)
image_tensor = transform(image).unsqueeze(0)

with torch.no_grad():
    output = model(image_tensor)
    predicted_class = torch.argmax(output, dim=1).item()
    print(f"Predicted class: {predicted_class}")
```

## Support

For issues and questions:

1. Check the troubleshooting section
2. Review the demo notebook: `notebooks/asl_demo.ipynb`
3. Run the demo script: `python demo.py`
4. Check the configuration options in `config.py`
