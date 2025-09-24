"""
Script to help download the ASL dataset.
This script provides instructions and links for downloading the ASL dataset.
"""

import os
import sys


def print_download_instructions():
    """Print instructions for downloading the ASL dataset."""
    print("=" * 80)
    print("ASL SIGN LANGUAGE DATASET DOWNLOAD INSTRUCTIONS")
    print("=" * 80)
    print()
    print("The ASL dataset contains 29 classes of sign language images:")
    print("- 26 classes for letters A-Z")
    print("- 3 additional classes: SPACE, DELETE, NOTHING")
    print()
    print("DATASET SOURCES:")
    print("-" * 40)
    print("1. Kaggle ASL Dataset:")
    print("   https://www.kaggle.com/datasets/grassknoted/asl-alphabet")
    print()
    print("2. ASL Alphabet Dataset:")
    print("   https://www.kaggle.com/datasets/ayuraj/asl-alphabet-dataset")
    print()
    print("3. Alternative sources:")
    print("   - Google Dataset Search: 'ASL alphabet dataset'")
    print("   - GitHub repositories with ASL datasets")
    print()
    print("DOWNLOAD STEPS:")
    print("-" * 40)
    print("1. Visit one of the dataset sources above")
    print("2. Download the dataset (usually as a ZIP file)")
    print("3. Place the ZIP file in your project directory")
    print("4. Run the setup script:")
    print("   python setup_data.py --data_dir data/asl_dataset --zip_file path/to/dataset.zip")
    print()
    print("ALTERNATIVE: Manual Setup")
    print("-" * 40)
    print("If you have the dataset files, organize them as follows:")
    print()
    print("data/asl_dataset/")
    print("├── train/")
    print("│   ├── A/")
    print("│   │   ├── image1.jpg")
    print("│   │   ├── image2.jpg")
    print("│   │   └── ...")
    print("│   ├── B/")
    print("│   ├── C/")
    print("│   ├── ...")
    print("│   ├── SPACE/")
    print("│   ├── DELETE/")
    print("│   └── NOTHING/")
    print("└── test/")
    print("    ├── A/")
    print("    ├── B/")
    print("    ├── C/")
    print("    ├── ...")
    print("    ├── SPACE/")
    print("    ├── DELETE/")
    print("    └── NOTHING/")
    print()
    print("Then run:")
    print("python setup_data.py --data_dir data/asl_dataset --organize_only")
    print()
    print("VERIFICATION:")
    print("-" * 40)
    print("After setup, verify your dataset:")
    print("python setup_data.py --data_dir data/asl_dataset --verify_only")
    print()
    print("QUICK START:")
    print("-" * 40)
    print("Once you have the dataset set up, you can:")
    print("1. Run the demo: python demo.py")
    print("2. Start training: python train.py --data_dir data/asl_dataset")
    print("3. Evaluate model: python evaluate.py --model_path models/best_model.pth")
    print()


def check_dataset_status():
    """Check if dataset is already set up."""
    data_dir = 'data/asl_dataset'
    
    if os.path.exists(data_dir):
        print("Dataset directory exists. Checking structure...")
        
        train_dir = os.path.join(data_dir, 'train')
        test_dir = os.path.join(data_dir, 'test')
        
        if os.path.exists(train_dir) and os.path.exists(test_dir):
            print("✓ Dataset structure looks correct!")
            
            # Count images
            total_train = 0
            total_test = 0
            
            for split in ['train', 'test']:
                split_dir = os.path.join(data_dir, split)
                for class_name in os.listdir(split_dir):
                    class_dir = os.path.join(split_dir, class_name)
                    if os.path.isdir(class_dir):
                        images = [f for f in os.listdir(class_dir) 
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                        if split == 'train':
                            total_train += len(images)
                        else:
                            total_test += len(images)
            
            print(f"Found {total_train} training images and {total_test} test images")
            
            if total_train > 0 and total_test > 0:
                print("✓ Dataset is ready to use!")
                return True
            else:
                print("✗ Dataset directories exist but contain no images")
                return False
        else:
            print("✗ Dataset structure is incomplete")
            return False
    else:
        print("✗ Dataset directory does not exist")
        return False


def main():
    """Main function."""
    print("ASL Dataset Setup Helper")
    print("=" * 40)
    print()
    
    # Check if dataset is already set up
    if check_dataset_status():
        print()
        print("Your dataset is ready! You can now:")
        print("- Run demo: python demo.py")
        print("- Start training: python train.py --data_dir data/asl_dataset")
        return
    
    print()
    print("Dataset not found or incomplete. Here are the download instructions:")
    print()
    print_download_instructions()


if __name__ == '__main__':
    main()
