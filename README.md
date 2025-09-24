# ASL Sign Language Detection System

A deep learning system that can detect and classify American Sign Language (ASL) hand gestures from images.

## Features

- Classifies 29 ASL classes: A-Z letters, SPACE, DELETE, and NOTHING
- CNN-based architecture optimized for sign language recognition
- Data augmentation for improved model robustness
- Comprehensive training and evaluation pipeline
- Real-time inference capabilities

## Dataset

The system uses the ASL dataset with:
- 26 classes for letters A-Z
- 3 additional classes: SPACE, DELETE, NOTHING
- Separate train and test sets
- Images organized in class-specific folders

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download the ASL dataset and place it in the `data/` directory

## Usage

### Training
```bash
python train.py --data_dir data/asl_dataset --epochs 50 --batch_size 32
```

### Inference
```bash
python predict.py --model_path models/asl_model.pth --image_path path/to/image.jpg
```

### Evaluation
```bash
python evaluate.py --model_path models/asl_model.pth --test_dir data/asl_dataset/test
```

## Project Structure

```
ASL/
├── data/                   # Dataset directory
├── models/                 # Saved model files
├── src/                    # Source code
│   ├── data/              # Data loading and preprocessing
│   ├── models/            # Model architectures
│   ├── training/          # Training utilities
│   └── utils/             # General utilities
├── notebooks/             # Jupyter notebooks for analysis
├── train.py              # Training script
├── predict.py            # Inference script
├── evaluate.py           # Evaluation script
└── requirements.txt      # Dependencies
```
