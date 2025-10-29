# 🦴 Bone Fracture Detection with YOLOv8

A complete deep learning project for detecting and classifying different types of bone fractures from X-ray images using YOLOv8 (Ultralytics).

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Training](#training)
- [Inference](#inference)
- [Results](#results)
- [Citation](#citation)
- [License](#license)

## 🎯 Overview

This project implements an object detection system using YOLOv8 to identify and classify bone fractures in X-ray images. The model can detect 7 different types of fractures:

1. **Elbow Positive** - Fractures in the elbow region
2. **Fingers Positive** - Fractures in finger bones
3. **Forearm Fracture** - Fractures in forearm bones (radius/ulna)
4. **Humerus Fracture** - Fractures in the upper arm bone
5. **Humerus** - General humerus bone detection
6. **Shoulder Fracture** - Fractures in the shoulder region
7. **Wrist Positive** - Fractures in the wrist area

## 📊 Dataset

### Dataset Citation
```
Bone Fracture Detection - Computer Vision Project
DOI: 10.13140/RG.2.2.14400.34569
ResearchGate: https://www.researchgate.net/publication/382268240_Bone_Fracture_Detection_Computer_Vision_Project
```

### Dataset Statistics
- **Training Images**: 3,631
- **Validation Images**: 348  
- **Test Images**: 169
- **Total Classes**: 7
- **Format**: YOLO format with bounding box annotations

### Dataset Structure
```
dataset/
├── images/
│   ├── train/          # Training images
│   ├── val/            # Validation images
│   └── test/           # Test images
└── labels/
    ├── train/          # Training labels (.txt files)
    ├── val/            # Validation labels (.txt files)
    └── test/           # Test labels (.txt files)
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM (16GB+ recommended)

### Install Dependencies

1. **Clone or download the project:**
   ```bash
   # If you have the project files, navigate to the directory
   cd bone_fracture_yolo_detection
   ```

2. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation:**
   ```bash
   python -c "import ultralytics; print('YOLOv8 installed successfully!')"
   ```

## 📁 Project Structure

```
bone_fracture_yolo_detection/
├── dataset/                           # Dataset directory
│   ├── images/
│   │   ├── train/                    # 3,631 training images
│   │   ├── val/                      # 348 validation images
│   │   └── test/                     # 169 test images
│   └── labels/
│       ├── train/                    # 3,631 training labels
│       ├── val/                      # 348 validation labels
│       └── test/                     # 169 test labels
├── train_yolo_bone_fracture.py       # Main training script
├── inference.py                       # Inference script
├── streamlit_app.py                   # Streamlit web application
├── launch_streamlit.py                # Streamlit launcher script
├── prepare_dataset.py                 # Dataset preparation utility
├── setup.py                          # Project setup script
├── example_usage.py                  # Usage examples
├── test_setup.py                     # Setup verification script
├── bone_fracture.yaml                # Dataset configuration
├── requirements.txt                   # Python dependencies
├── README.md                         # This file
├── PROJECT_SUMMARY.md                # Project summary
└── yolov8n.pt                       # Pre-trained YOLOv8 nano model
```

## 💻 Usage

### Quick Start

1. **Prepare your dataset:**
   - Copy your X-ray images to `dataset/images/train/`, `dataset/images/val/`, and `dataset/images/test/`
   - Copy corresponding label files to `dataset/labels/train/`, `dataset/labels/val/`, and `dataset/labels/test/`

2. **Train the model:**
   ```bash
   python train_yolo_bone_fracture.py
   ```

3. **Run inference:**
   ```bash
   python inference.py --model runs/train/bone_fracture_detection/weights/best.pt --source path/to/image.jpg --save
   ```

4. **Launch web application:**
   ```bash
   python launch_streamlit.py
   ```

## 🏋️ Training

### Basic Training
```bash
python train_yolo_bone_fracture.py
```

### Advanced Training Options
```bash
python train_yolo_bone_fracture.py --epochs 100 --batch-size 16 --img-size 640 --model-size s
```

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 50 | Number of training epochs |
| `--batch-size` | 8 | Batch size for training |
| `--img-size` | 640 | Input image size |
| `--model-size` | n | YOLOv8 model size (n/s/m/l/x) |

### Model Sizes
- **n** (nano): Fastest, smallest model
- **s** (small): Good balance of speed and accuracy
- **m** (medium): Better accuracy, slower
- **l** (large): High accuracy, slower
- **x** (extra-large): Best accuracy, slowest

### Training Outputs
After training, you'll find:
- **Model weights**: `runs/train/bone_fracture_detection/weights/best.pt`
- **Training plots**: `runs/train/bone_fracture_detection/`
- **Validation results**: Metrics and confusion matrix
- **Sample predictions**: Visualized results

## 🌐 Web Application (Streamlit)

### Launch the Web App
```bash
python launch_streamlit.py
```

The web application provides a user-friendly interface for bone fracture detection:

### Features
- **📤 Image Upload**: Upload X-ray images directly through the web interface
- **🎯 Real-time Detection**: Get instant fracture detection results
- **📊 Visual Results**: See bounding boxes and confidence scores overlaid on images
- **📈 Detection Summary**: View detailed statistics about detected fractures
- **💾 Download Results**: Save detection results as images
- **⚙️ Customizable Settings**: Adjust confidence thresholds and model selection

### Model Options
- **Custom Trained Model**: Use your trained bone fracture detection model
- **Pre-trained YOLOv8n**: Use the general YOLOv8 model for basic object detection

### Usage
1. Launch the app: `python launch_streamlit.py`
2. Open your browser to `http://localhost:8501`
3. Upload an X-ray image
4. Adjust confidence threshold if needed
5. Click "Detect Fractures"
6. View results and download if desired

## 🔍 Inference

### Single Image Inference
```bash
python inference.py --model runs/train/bone_fracture_detection/weights/best.pt --source image.jpg --save
```

### Batch Inference
```bash
python inference.py --model runs/train/bone_fracture_detection/weights/best.pt --source dataset/images/test --batch --output-dir results
```

### Inference Parameters

| Parameter | Description |
|-----------|-------------|
| `--model` | Path to trained model weights |
| `--source` | Path to image, directory, or video |
| `--conf` | Confidence threshold (default: 0.25) |
| `--save` | Save results to file |
| `--batch` | Run batch inference on directory |

### Example Usage
```bash
# Detect fractures in a single X-ray
python inference.py --model best.pt --source xray.jpg --conf 0.3 --save

# Process all test images
python inference.py --model best.pt --source dataset/images/test --batch --conf 0.25
```

## 📈 Results

### Expected Performance
With proper training, you can expect:
- **mAP50**: 0.7-0.9 (depending on dataset quality)
- **mAP50-95**: 0.5-0.7
- **Precision**: 0.8-0.95
- **Recall**: 0.7-0.9

### Visualization
The model outputs:
- Bounding boxes around detected fractures
- Class labels with confidence scores
- Color-coded detections for easy interpretation

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```bash
   # Reduce batch size
   python train_yolo_bone_fracture.py --batch-size 4
   ```

2. **No Training Images Found**
   - Ensure images are in `dataset/images/train/`
   - Check file extensions (.jpg, .jpeg, .png)

3. **Poor Detection Results**
   - Increase training epochs: `--epochs 100`
   - Use larger model: `--model-size s` or `--model-size m`
   - Adjust confidence threshold: `--conf 0.1`

4. **Slow Training**
   - Use GPU if available
   - Reduce image size: `--img-size 416`
   - Use smaller model: `--model-size n`

### Performance Tips

1. **For Better Accuracy:**
   - Use larger model size (s, m, l, x)
   - Train for more epochs
   - Use higher resolution images
   - Ensure high-quality annotations

2. **For Faster Training:**
   - Use GPU acceleration
   - Use smaller model size (n)
   - Reduce image size
   - Increase batch size (if memory allows)

## 📚 Additional Resources

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [OpenCV Documentation](https://docs.opencv.org/)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit:
- Bug reports
- Feature requests
- Code improvements
- Documentation updates

## 📄 Citation

If you use this project in your research, please cite:

```bibtex
@misc{bone_fracture_detection_2024,
  title={Bone Fracture Detection - Computer Vision Project},
  author={ResearchGate},
  year={2024},
  doi={10.13140/RG.2.2.14400.34569},
  url={https://www.researchgate.net/publication/382268240_Bone_Fracture_Detection_Computer_Vision_Project}
}
```

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

The dataset is licensed under CC BY 4.0 as specified in the original source.

---

**⚠️ Medical Disclaimer**: This project is for educational and research purposes only. It should not be used for actual medical diagnosis without proper validation and regulatory approval.
