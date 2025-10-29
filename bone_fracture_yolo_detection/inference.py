#!/usr/bin/env python3
"""
Bone Fracture Detection - Inference Script
==========================================

This script performs inference on X-ray images using a trained YOLOv8 model
to detect and classify bone fractures.

Usage:
    python inference.py --model path/to/model.pt --source path/to/image.jpg
    python inference.py --model runs/train/bone_fracture_detection/weights/best.pt --source dataset/images/test --save

Author: AI Assistant
Date: 2025
"""

import os
import sys
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO
import torch

# Class names for bone fracture detection
CLASS_NAMES = [
    'elbow positive',
    'fingers positive', 
    'forearm fracture',
    'humerus fracture',
    'humerus',
    'shoulder fracture',
    'wrist positive'
]

def load_model(model_path):
    """
    Load the trained YOLOv8 model.
    
    Args:
        model_path (str): Path to the trained model weights
        
    Returns:
        YOLO: Loaded YOLOv8 model
    """
    if not os.path.exists(model_path):
        print(f"❌ Error: Model file not found at {model_path}")
        print(f"   Current directory: {os.getcwd()}")
        print("   Please check the path and try again.")
        sys.exit(1)
    
    print(f"📦 Loading model from {model_path}")
    try:
        model = YOLO(model_path)
        print("✅ Model loaded successfully!")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        print("   The model file might be corrupted or incompatible.")
        sys.exit(1)

def preprocess_image(image_path):
    """
    Preprocess the input image for inference.
    
    Args:
        image_path (str): Path to the input image
        
    Returns:
        np.ndarray: Preprocessed image
    """
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Error: Could not read image from {image_path}")
        return None
    
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    return image_rgb

def run_inference(model, source, conf_threshold=0.25, save_results=True):
    """
    Run inference on the given source.
    
    Args:
        model (YOLO): Trained YOLOv8 model
        source (str): Path to image, directory, or video
        conf_threshold (float): Confidence threshold for detections
        save_results (bool): Whether to save results
        
    Returns:
        list: List of detection results
    """
    print(f"🔍 Running inference on {source}")
    print(f"   Confidence threshold: {conf_threshold}")
    
    # Run prediction
    results = model.predict(
        source=source,
        conf=conf_threshold,
        save=save_results,
        project='inference_results',
        name='bone_fracture_detection',
        exist_ok=True,
        show_labels=True,
        show_conf=True,
        line_width=2
    )
    
    print("✅ Inference completed!")
    return results

def visualize_results(results, save_path=None):
    """
    Visualize the detection results.
    
    Args:
        results (list): Detection results from YOLOv8
        save_path (str): Path to save visualization
    """
    print("🎨 Visualizing results...")
    
    for i, result in enumerate(results):
        # Get the image
        image = result.orig_img
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(image)
        ax.set_title(f"Bone Fracture Detection Results", fontsize=16, fontweight='bold')
        
        # Plot detections
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()  # Get bounding boxes
            confidences = result.boxes.conf.cpu().numpy()  # Get confidences
            class_ids = result.boxes.cls.cpu().numpy().astype(int)  # Get class IDs
            
            # Plot each detection
            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                x1, y1, x2, y2 = box
                
                # Draw bounding box
                rect = plt.Rectangle(
                    (x1, y1), x2-x1, y2-y1,
                    fill=False, color='red', linewidth=2
                )
                ax.add_patch(rect)
                
                # Add label
                label = f"{CLASS_NAMES[cls_id]}: {conf:.2f}"
                ax.text(
                    x1, y1-5, label,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.7),
                    fontsize=10, color='white', fontweight='bold'
                )
        
        ax.axis('off')
        
        # Save or show
        if save_path:
            plt.savefig(f"{save_path}_result_{i}.png", dpi=300, bbox_inches='tight')
            print(f"📁 Visualization saved to {save_path}_result_{i}.png")
        else:
            plt.show()
        
        plt.close()

def print_detection_summary(results):
    """
    Print a summary of detection results.
    
    Args:
        results (list): Detection results from YOLOv8
    """
    print("\n📊 Detection Summary:")
    print("=" * 40)
    
    total_detections = 0
    class_counts = {name: 0 for name in CLASS_NAMES}
    
    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()
            
            for cls_id, conf in zip(class_ids, confidences):
                class_name = CLASS_NAMES[cls_id]
                class_counts[class_name] += 1
                total_detections += 1
                print(f"   {class_name}: {conf:.3f}")
    
    print(f"\nTotal detections: {total_detections}")
    print("\nClass distribution:")
    for class_name, count in class_counts.items():
        if count > 0:
            print(f"   {class_name}: {count}")

def batch_inference(model, input_dir, output_dir, conf_threshold=0.25):
    """
    Run batch inference on all images in a directory.
    
    Args:
        model (YOLO): Trained YOLOv8 model
        input_dir (str): Directory containing input images
        output_dir (str): Directory to save results
        conf_threshold (float): Confidence threshold
    """
    print(f"📁 Running batch inference on {input_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(image_extensions)]
    
    if not image_files:
        print(f"❌ No image files found in {input_dir}")
        return
    
    print(f"   Found {len(image_files)} images")
    
    # Process each image
    for i, image_file in enumerate(image_files):
        print(f"   Processing {i+1}/{len(image_files)}: {image_file}")
        
        image_path = os.path.join(input_dir, image_file)
        results = run_inference(model, image_path, conf_threshold, save_results=False)
        
        # Save individual result
        visualize_results(results, os.path.join(output_dir, image_file.split('.')[0]))
    
    print(f"✅ Batch inference completed! Results saved to {output_dir}")

def main():
    """
    Main function for inference.
    """
    parser = argparse.ArgumentParser(description='Bone Fracture Detection Inference')
    parser.add_argument('--model', type=str, required=True, 
                       help='Path to trained model weights (.pt file)')
    parser.add_argument('--source', type=str, required=True,
                       help='Path to image, directory, or video')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (default: 0.25)')
    parser.add_argument('--save', action='store_true',
                       help='Save results to file')
    parser.add_argument('--batch', action='store_true',
                       help='Run batch inference on directory')
    parser.add_argument('--output-dir', type=str, default='inference_results',
                       help='Output directory for batch results')
    
    args = parser.parse_args()
    
    print("🦴 Bone Fracture Detection - Inference")
    print("=" * 45)
    
    # Load model
    model = load_model(args.model)
    
    # Check if source exists
    if not os.path.exists(args.source):
        print(f"❌ Error: Source path not found: {args.source}")
        sys.exit(1)
    
    # Run inference
    if args.batch and os.path.isdir(args.source):
        # Batch inference
        batch_inference(model, args.source, args.output_dir, args.conf)
    else:
        # Single image or video inference
        results = run_inference(model, args.source, args.conf, args.save)
        
        # Print summary
        print_detection_summary(results)
        
        # Visualize results
        if args.save:
            visualize_results(results, 'inference_result')
        else:
            visualize_results(results)
    
    print("\n🎉 Inference completed successfully!")

if __name__ == "__main__":
    main()
