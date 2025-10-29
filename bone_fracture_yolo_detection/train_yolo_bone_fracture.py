#!/usr/bin/env python3
"""
Bone Fracture Detection using YOLOv8
====================================

This script trains a YOLOv8 model to detect and classify different types of bone fractures
from X-ray images.

Dataset Citation:
Bone Fracture Detection - Computer Vision Project
DOI: 10.13140/RG.2.2.14400.34569
ResearchGate: https://www.researchgate.net/publication/382268240_Bone_Fracture_Detection_Computer_Vision_Project

Classes to detect:
1. Elbow Positive
2. Fingers Positive  
3. Forearm Fracture
4. Humerus Fracture
5. Humerus
6. Shoulder Fracture
7. Wrist Positive

Author: AI Assistant
Date: 2025
"""

import os
import sys
import argparse
import matplotlib.pyplot as plt
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import torch

def setup_environment():
    """
    Setup the training environment and check dependencies.
    """
    print("🔧 Setting up environment...")
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠️  CUDA not available, using CPU")
    
    # Check if dataset exists
    if not os.path.exists('bone_fracture.yaml'):
        print("❌ Error: bone_fracture.yaml not found!")
        print("   Make sure you're running this script from the project root directory.")
        print("   Current directory:", os.getcwd())
        sys.exit(1)
    
    print("✅ Environment setup complete!")

def prepare_dataset():
    """
    Prepare and validate the dataset structure.
    """
    print("\n📁 Preparing dataset...")
    
    # Check dataset structure
    required_dirs = [
        'dataset/images/train',
        'dataset/images/val', 
        'dataset/images/test',
        'dataset/labels/train',
        'dataset/labels/val',
        'dataset/labels/test'
    ]
    
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            print(f"⚠️  Directory {dir_path} not found. Creating...")
            os.makedirs(dir_path, exist_ok=True)
    
    # Count files in each split
    train_images = len([f for f in os.listdir('dataset/images/train') if f.endswith(('.jpg', '.jpeg', '.png'))])
    val_images = len([f for f in os.listdir('dataset/images/val') if f.endswith(('.jpg', '.jpeg', '.png'))])
    test_images = len([f for f in os.listdir('dataset/images/test') if f.endswith(('.jpg', '.jpeg', '.png'))])
    
    print(f"📊 Dataset statistics:")
    print(f"   Training images: {train_images}")
    print(f"   Validation images: {val_images}")
    print(f"   Test images: {test_images}")
    
    if train_images == 0:
        print("❌ Error: No training images found!")
        print("   Please copy your dataset images to dataset/images/train/")
        sys.exit(1)
    
    print("✅ Dataset preparation complete!")

def train_model(epochs=50, batch_size=8, img_size=640, model_size='n'):
    """
    Train the YOLOv8 model for bone fracture detection.
    
    Args:
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        img_size (int): Input image size
        model_size (str): YOLOv8 model size ('n', 's', 'm', 'l', 'x')
    """
    print(f"\n🚀 Starting YOLOv8 training...")
    print(f"   Model: YOLOv8{model_size}")
    print(f"   Epochs: {epochs}")
    print(f"   Batch size: {batch_size}")
    print(f"   Image size: {img_size}")
    
    # Load a pre-trained YOLOv8 model
    model = YOLO(f'yolov8{model_size}.pt')
    
    # Train the model
    try:
        results = model.train(
            data='bone_fracture.yaml',
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            project='runs/train',
            name='bone_fracture_detection',
            exist_ok=True,
            patience=10,  # Early stopping patience
            save=True,
            save_period=10,  # Save checkpoint every 10 epochs
            cache=True,  # Cache images for faster training
            workers=8,  # Number of dataloader workers
            verbose=True
        )
        
        print("✅ Training completed successfully!")
        return model, results
        
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        sys.exit(1)

def evaluate_model(model):
    """
    Evaluate the trained model on validation set.
    """
    print("\n📊 Evaluating model...")
    
    try:
        # Run validation
        metrics = model.val()
        
        print("📈 Validation Results:")
        print(f"   mAP50: {metrics.box.map50:.3f}")
        print(f"   mAP50-95: {metrics.box.map:.3f}")
        print(f"   Precision: {metrics.box.mp:.3f}")
        print(f"   Recall: {metrics.box.mr:.3f}")
        
        return metrics
        
    except Exception as e:
        print(f"❌ Evaluation failed: {str(e)}")
        return None

def visualize_predictions(model, num_samples=5):
    """
    Visualize model predictions on validation images.
    """
    print(f"\n🎨 Visualizing {num_samples} predictions...")
    
    try:
        # Get validation images
        val_dir = 'dataset/images/val'
        val_images = [f for f in os.listdir(val_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        if len(val_images) == 0:
            print("⚠️  No validation images found for visualization")
            return
        
        # Select random samples
        import random
        sample_images = random.sample(val_images, min(num_samples, len(val_images)))
        
        # Create output directory
        os.makedirs('predictions', exist_ok=True)
        
        # Run predictions
        for img_name in sample_images:
            img_path = os.path.join(val_dir, img_name)
            results = model.predict(
                source=img_path,
                conf=0.25,  # Confidence threshold
                save=True,
                project='predictions',
                name='sample_predictions',
                exist_ok=True
            )
        
        print("✅ Predictions saved to predictions/sample_predictions/")
        
    except Exception as e:
        print(f"❌ Visualization failed: {str(e)}")

def export_model(model):
    """
    Export the trained model to different formats.
    """
    print("\n📦 Exporting model...")
    
    try:
        # Export to ONNX format
        model.export(format='onnx', dynamic=True, simplify=True)
        print("✅ Model exported to ONNX format")
        
        # Export to TorchScript
        model.export(format='torchscript')
        print("✅ Model exported to TorchScript format")
        
    except Exception as e:
        print(f"❌ Export failed: {str(e)}")

def main():
    """
    Main function to run the complete training pipeline.
    """
    parser = argparse.ArgumentParser(description='Train YOLOv8 for Bone Fracture Detection')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size for training')
    parser.add_argument('--img-size', type=int, default=640, help='Input image size')
    parser.add_argument('--model-size', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'], 
                       help='YOLOv8 model size')
    parser.add_argument('--skip-training', action='store_true', help='Skip training and only evaluate')
    parser.add_argument('--visualize', action='store_true', help='Visualize predictions after training')
    
    args = parser.parse_args()
    
    print("🦴 Bone Fracture Detection with YOLOv8")
    print("=" * 50)
    
    # Setup environment
    setup_environment()
    
    # Prepare dataset
    prepare_dataset()
    
    if not args.skip_training:
        # Train the model
        model, results = train_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            img_size=args.img_size,
            model_size=args.model_size
        )
    else:
        # Load the best trained model
        model_path = 'runs/train/bone_fracture_detection/weights/best.pt'
        if os.path.exists(model_path):
            model = YOLO(model_path)
            print(f"✅ Loaded trained model from {model_path}")
        else:
            print("❌ No trained model found. Please train first or remove --skip-training flag.")
            sys.exit(1)
    
    # Evaluate the model
    metrics = evaluate_model(model)
    
    # Visualize predictions if requested
    if args.visualize:
        visualize_predictions(model)
    
    # Export the model
    export_model(model)
    
    print("\n🎉 Training pipeline completed successfully!")
    print("📁 Check the following directories for results:")
    print("   - runs/train/bone_fracture_detection/ (training results)")
    print("   - predictions/ (sample predictions)")
    print("   - bone_fracture_detection.onnx (exported model)")

if __name__ == "__main__":
    main()
