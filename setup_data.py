"""
Data setup script for ASL sign language dataset.
This script helps download and organize the ASL dataset.
"""

import os
import sys
import argparse
import zipfile
import requests
from urllib.parse import urlparse
from pathlib import Path
import shutil


def download_file(url: str, destination: str) -> bool:
    """
    Download a file from URL to destination.
    
    Args:
        url: URL to download from
        destination: Local path to save the file
        
    Returns:
        bool: True if download successful, False otherwise
    """
    try:
        print(f"Downloading {url}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(destination, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        progress = (downloaded / total_size) * 100
                        print(f"\rProgress: {progress:.1f}%", end='', flush=True)
        
        print(f"\nDownload completed: {destination}")
        return True
        
    except Exception as e:
        print(f"\nError downloading {url}: {e}")
        return False


def extract_zip(zip_path: str, extract_to: str) -> bool:
    """
    Extract a zip file to a directory.
    
    Args:
        zip_path: Path to the zip file
        extract_to: Directory to extract to
        
    Returns:
        bool: True if extraction successful, False otherwise
    """
    try:
        print(f"Extracting {zip_path} to {extract_to}...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        
        print("Extraction completed!")
        return True
        
    except Exception as e:
        print(f"Error extracting {zip_path}: {e}")
        return False


def organize_dataset(data_dir: str) -> bool:
    """
    Organize the dataset into proper train/test structure.
    
    Args:
        data_dir: Path to the dataset directory
        
    Returns:
        bool: True if organization successful, False otherwise
    """
    try:
        print("Organizing dataset structure...")
        
        # Expected ASL classes
        asl_classes = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
            'SPACE', 'DELETE', 'NOTHING'
        ]
        
        # Check if dataset is already organized
        train_dir = os.path.join(data_dir, 'train')
        test_dir = os.path.join(data_dir, 'test')
        
        if os.path.exists(train_dir) and os.path.exists(test_dir):
            print("Dataset appears to be already organized.")
            return True
        
        # Look for common dataset structures
        possible_structures = [
            # Structure 1: Direct class folders
            lambda: os.path.exists(os.path.join(data_dir, 'A')),
            # Structure 2: Train/Test with class folders
            lambda: any(os.path.exists(os.path.join(data_dir, split, 'A')) for split in ['train', 'test']),
            # Structure 3: ASL_Dataset folder
            lambda: os.path.exists(os.path.join(data_dir, 'ASL_Dataset')),
        ]
        
        # Check which structure exists
        structure_found = False
        for i, check_structure in enumerate(possible_structures):
            if check_structure():
                structure_found = True
                print(f"Found dataset structure {i+1}")
                break
        
        if not structure_found:
            print("Could not identify dataset structure. Please check the dataset organization.")
            return False
        
        # If structure 3 (ASL_Dataset folder), move contents up
        asl_dataset_dir = os.path.join(data_dir, 'ASL_Dataset')
        if os.path.exists(asl_dataset_dir):
            print("Moving ASL_Dataset contents to main directory...")
            for item in os.listdir(asl_dataset_dir):
                src = os.path.join(asl_dataset_dir, item)
                dst = os.path.join(data_dir, item)
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.move(src, dst)
            os.rmdir(asl_dataset_dir)
        
        # Create train/test directories if they don't exist
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        # If classes are directly in data_dir, we need to split them
        if os.path.exists(os.path.join(data_dir, 'A')):
            print("Splitting dataset into train/test sets...")
            
            for class_name in asl_classes:
                class_dir = os.path.join(data_dir, class_name)
                if os.path.exists(class_dir):
                    # Create class directories in train and test
                    train_class_dir = os.path.join(train_dir, class_name)
                    test_class_dir = os.path.join(test_dir, class_name)
                    os.makedirs(train_class_dir, exist_ok=True)
                    os.makedirs(test_class_dir, exist_ok=True)
                    
                    # Get all images in the class directory
                    images = [f for f in os.listdir(class_dir) 
                             if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    
                    if images:
                        # Split 80% train, 20% test
                        split_idx = int(len(images) * 0.8)
                        train_images = images[:split_idx]
                        test_images = images[split_idx:]
                        
                        # Move images to train/test directories
                        for img in train_images:
                            src = os.path.join(class_dir, img)
                            dst = os.path.join(train_class_dir, img)
                            shutil.move(src, dst)
                        
                        for img in test_images:
                            src = os.path.join(class_dir, img)
                            dst = os.path.join(test_class_dir, img)
                            shutil.move(src, dst)
                        
                        print(f"  {class_name}: {len(train_images)} train, {len(test_images)} test")
                    
                    # Remove empty class directory
                    if not os.listdir(class_dir):
                        os.rmdir(class_dir)
        
        print("Dataset organization completed!")
        return True
        
    except Exception as e:
        print(f"Error organizing dataset: {e}")
        return False


def verify_dataset(data_dir: str) -> bool:
    """
    Verify that the dataset is properly organized.
    
    Args:
        data_dir: Path to the dataset directory
        
    Returns:
        bool: True if dataset is valid, False otherwise
    """
    try:
        print("Verifying dataset...")
        
        # Expected ASL classes
        asl_classes = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
            'SPACE', 'DELETE', 'NOTHING'
        ]
        
        train_dir = os.path.join(data_dir, 'train')
        test_dir = os.path.join(data_dir, 'test')
        
        if not os.path.exists(train_dir) or not os.path.exists(test_dir):
            print("Error: train or test directory not found!")
            return False
        
        total_train_images = 0
        total_test_images = 0
        
        print("Class distribution:")
        print("-" * 40)
        
        for class_name in asl_classes:
            train_class_dir = os.path.join(train_dir, class_name)
            test_class_dir = os.path.join(test_dir, class_name)
            
            train_count = 0
            test_count = 0
            
            if os.path.exists(train_class_dir):
                train_count = len([f for f in os.listdir(train_class_dir) 
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            
            if os.path.exists(test_class_dir):
                test_count = len([f for f in os.listdir(test_class_dir) 
                                if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            
            total_train_images += train_count
            total_test_images += test_count
            
            print(f"{class_name:8}: {train_count:4} train, {test_count:4} test")
        
        print("-" * 40)
        print(f"Total: {total_train_images:4} train, {total_test_images:4} test")
        print(f"Grand total: {total_train_images + total_test_images} images")
        
        if total_train_images == 0 or total_test_images == 0:
            print("Error: No images found in train or test sets!")
            return False
        
        print("Dataset verification completed successfully!")
        return True
        
    except Exception as e:
        print(f"Error verifying dataset: {e}")
        return False


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Setup ASL Sign Language Dataset')
    
    parser.add_argument('--data_dir', type=str, default='data/asl_dataset',
                       help='Directory to store the dataset')
    parser.add_argument('--download_url', type=str, default=None,
                       help='URL to download the dataset from')
    parser.add_argument('--zip_file', type=str, default=None,
                       help='Path to existing zip file')
    parser.add_argument('--organize_only', action='store_true',
                       help='Only organize existing dataset, do not download')
    parser.add_argument('--verify_only', action='store_true',
                       help='Only verify existing dataset')
    
    args = parser.parse_args()
    
    # Create data directory
    os.makedirs(args.data_dir, exist_ok=True)
    
    if args.verify_only:
        # Only verify existing dataset
        if verify_dataset(args.data_dir):
            print("Dataset verification successful!")
        else:
            print("Dataset verification failed!")
            sys.exit(1)
        return
    
    if not args.organize_only:
        # Download dataset if URL provided
        if args.download_url:
            zip_filename = os.path.basename(urlparse(args.download_url).path)
            zip_path = os.path.join(args.data_dir, zip_filename)
            
            if download_file(args.download_url, zip_path):
                if extract_zip(zip_path, args.data_dir):
                    # Remove zip file after extraction
                    os.remove(zip_path)
                else:
                    print("Failed to extract dataset!")
                    sys.exit(1)
            else:
                print("Failed to download dataset!")
                sys.exit(1)
        
        # Extract from existing zip file
        elif args.zip_file:
            if not os.path.exists(args.zip_file):
                print(f"Error: Zip file {args.zip_file} does not exist!")
                sys.exit(1)
            
            if not extract_zip(args.zip_file, args.data_dir):
                print("Failed to extract dataset!")
                sys.exit(1)
    
    # Organize dataset
    if organize_dataset(args.data_dir):
        # Verify dataset
        if verify_dataset(args.data_dir):
            print("\nDataset setup completed successfully!")
            print(f"Dataset location: {args.data_dir}")
            print("\nYou can now run training with:")
            print(f"python train.py --data_dir {args.data_dir}")
        else:
            print("Dataset verification failed!")
            sys.exit(1)
    else:
        print("Failed to organize dataset!")
        sys.exit(1)


if __name__ == '__main__':
    main()
