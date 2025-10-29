#!/usr/bin/env python3
"""
Bone Fracture Detection - Streamlit Web Application
==================================================

A user-friendly web interface for bone fracture detection using YOLOv8.
Users can upload X-ray images and get real-time fracture detection results.

Usage: streamlit run streamlit_app.py

Author: AI Assistant
Date: 2025
"""

import streamlit as st
import cv2
import numpy as np
import os
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import io

# Configure page
st.set_page_config(
    page_title="🦴 Bone Fracture Detection",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .detection-box {
        border: 2px solid #ff4444;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: #fff5f5;
    }
    .stButton > button {
        background-color: #1f77b4;
        color: white;
        border-radius: 0.5rem;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #0d5aa7;
    }
</style>
""", unsafe_allow_html=True)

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

# Color mapping for different fracture types
CLASS_COLORS = {
    0: '#FF6B6B',  # elbow positive - red
    1: '#4ECDC4',  # fingers positive - teal
    2: '#45B7D1',  # forearm fracture - blue
    3: '#96CEB4',  # humerus fracture - green
    4: '#FFEAA7',  # humerus - yellow
    5: '#DDA0DD',  # shoulder fracture - purple
    6: '#FFB347'   # wrist positive - orange
}

@st.cache_resource
def load_model(model_path):
    """
    Load the YOLOv8 model with caching.
    
    Args:
        model_path (str): Path to the model file
        
    Returns:
        YOLO: Loaded model
    """
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def preprocess_image(image):
    """
    Preprocess the uploaded image.
    
    Args:
        image: PIL Image or numpy array
        
    Returns:
        numpy.ndarray: Preprocessed image
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Convert RGB to BGR for OpenCV
    if len(image.shape) == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    return image

def run_inference(model, image, conf_threshold=0.25):
    """
    Run inference on the image.
    
    Args:
        model: YOLOv8 model
        image: Input image
        conf_threshold: Confidence threshold
        
    Returns:
        list: Detection results
    """
    try:
        results = model.predict(
            source=image,
            conf=conf_threshold,
            save=False,
            verbose=False
        )
        return results
    except Exception as e:
        st.error(f"Inference error: {str(e)}")
        return None

def visualize_results(image, results, conf_threshold=0.25):
    """
    Visualize detection results on the image.
    
    Args:
        image: Original image
        results: Detection results
        conf_threshold: Confidence threshold
        
    Returns:
        PIL.Image: Image with visualizations
    """
    # Convert to RGB if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        vis_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        vis_image = image.copy()
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(vis_image)
    ax.set_title("Bone Fracture Detection Results", fontsize=16, fontweight='bold')
    
    detections = []
    
    if results and len(results) > 0:
        result = results[0]
        
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                if conf >= conf_threshold:
                    x1, y1, x2, y2 = box
                    
                    # Get class info
                    class_name = CLASS_NAMES[cls_id]
                    color = CLASS_COLORS.get(cls_id, '#FF0000')
                    
                    # Draw bounding box
                    rect = patches.Rectangle(
                        (x1, y1), x2-x1, y2-y1,
                        linewidth=3, edgecolor=color, facecolor='none'
                    )
                    ax.add_patch(rect)
                    
                    # Add label
                    label = f"{class_name}: {conf:.2f}"
                    ax.text(
                        x1, y1-10, label,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.8),
                        fontsize=12, color='white', fontweight='bold'
                    )
                    
                    detections.append({
                        'class': class_name,
                        'confidence': conf,
                        'bbox': [x1, y1, x2, y2]
                    })
    
    ax.axis('off')
    
    # Convert matplotlib figure to PIL Image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    pil_image = Image.open(buf)
    plt.close(fig)
    
    return pil_image, detections

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🦴 Bone Fracture Detection</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    
    # Model selection
    st.sidebar.subheader("📦 Model Selection")
    
    # Check for trained models
    model_options = []
    model_paths = {}
    
    # Check for custom trained model
    custom_model_path = "runs/train/bone_fracture_detection/weights/best.pt"
    if os.path.exists(custom_model_path):
        model_options.append("Custom Trained Model (Best)")
        model_paths["Custom Trained Model (Best)"] = custom_model_path
    
    # Check for other trained models
    if os.path.exists("runs/train"):
        for root, dirs, files in os.walk("runs/train"):
            for file in files:
                if file.endswith('.pt') and 'best' in file:
                    model_name = f"Custom Model ({os.path.basename(root)})"
                    model_options.append(model_name)
                    model_paths[model_name] = os.path.join(root, file)
    
    # Add pre-trained model option
    model_options.append("Pre-trained YOLOv8n (General)")
    model_paths["Pre-trained YOLOv8n (General)"] = "yolov8n.pt"
    
    selected_model = st.sidebar.selectbox(
        "Choose Model:",
        model_options,
        help="Select the model to use for detection"
    )
    
    # Confidence threshold
    conf_threshold = st.sidebar.slider(
        "Confidence Threshold:",
        min_value=0.1,
        max_value=0.9,
        value=0.25,
        step=0.05,
        help="Minimum confidence for detections"
    )
    
    # Load model
    model_path = model_paths[selected_model]
    model = load_model(model_path)
    
    if model is None:
        st.error("❌ Failed to load model. Please check the model file.")
        return
    
    st.sidebar.success(f"✅ Model loaded: {selected_model}")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload X-ray Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an X-ray image...",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload an X-ray image to detect bone fractures"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Convert to numpy array for processing
            image_array = np.array(image)
            
            # Run inference button
            if st.button("🔍 Detect Fractures", type="primary"):
                with st.spinner("Running fracture detection..."):
                    # Preprocess image
                    processed_image = preprocess_image(image_array)
                    
                    # Run inference
                    results = run_inference(model, processed_image, conf_threshold)
                    
                    if results is not None:
                        # Visualize results
                        result_image, detections = visualize_results(
                            processed_image, results, conf_threshold
                        )
                        
                        # Store results in session state
                        st.session_state['detections'] = detections
                        st.session_state['result_image'] = result_image
                        st.session_state['original_image'] = image
    
    with col2:
        st.subheader("🎯 Detection Results")
        
        if 'detections' in st.session_state and 'result_image' in st.session_state:
            # Display result image
            st.image(
                st.session_state['result_image'], 
                caption="Detection Results", 
                use_column_width=True
            )
            
            # Display detection summary
            detections = st.session_state['detections']
            
            if detections:
                st.markdown("### 📊 Detection Summary")
                
                # Count detections by class
                class_counts = {}
                for det in detections:
                    class_name = det['class']
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                
                # Display metrics
                col_metrics1, col_metrics2, col_metrics3 = st.columns(3)
                
                with col_metrics1:
                    st.metric("Total Detections", len(detections))
                
                with col_metrics2:
                    st.metric("Fracture Types", len(class_counts))
                
                with col_metrics3:
                    avg_conf = np.mean([det['confidence'] for det in detections])
                    st.metric("Avg Confidence", f"{avg_conf:.2f}")
                
                # Display individual detections
                st.markdown("### 🔍 Individual Detections")
                
                for i, detection in enumerate(detections):
                    with st.container():
                        st.markdown(f"""
                        <div class="detection-box">
                            <h4>Detection #{i+1}</h4>
                            <p><strong>Type:</strong> {detection['class']}</p>
                            <p><strong>Confidence:</strong> {detection['confidence']:.3f}</p>
                            <p><strong>Location:</strong> ({detection['bbox'][0]:.0f}, {detection['bbox'][1]:.0f}) to ({detection['bbox'][2]:.0f}, {detection['bbox'][3]:.0f})</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Download results
                st.markdown("### 💾 Download Results")
                
                # Convert result image to bytes for download
                img_buffer = io.BytesIO()
                st.session_state['result_image'].save(img_buffer, format='PNG')
                img_buffer.seek(0)
                
                st.download_button(
                    label="📥 Download Result Image",
                    data=img_buffer.getvalue(),
                    file_name=f"fracture_detection_result_{len(detections)}_detections.png",
                    mime="image/png"
                )
                
            else:
                st.info("ℹ️ No fractures detected in the image.")
                st.markdown("""
                **Possible reasons:**
                - The image doesn't contain visible fractures
                - Try lowering the confidence threshold
                - Ensure the image shows bone structures clearly
                """)
        else:
            st.info("👆 Upload an X-ray image and click 'Detect Fractures' to see results.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p><strong>🦴 Bone Fracture Detection System</strong></p>
        <p>Powered by YOLOv8 | Built with Streamlit</p>
        <p><em>For educational and research purposes only. Not for medical diagnosis.</em></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Information section
    with st.expander("ℹ️ About This Application"):
        st.markdown("""
        ### 🎯 Purpose
        This application uses YOLOv8 (You Only Look Once) deep learning model to detect 
        and classify different types of bone fractures in X-ray images.
        
        ### 🔬 Detected Fracture Types
        - **Elbow Positive**: Fractures in the elbow region
        - **Fingers Positive**: Fractures in finger bones  
        - **Forearm Fracture**: Fractures in forearm bones (radius/ulna)
        - **Humerus Fracture**: Fractures in the upper arm bone
        - **Humerus**: General humerus bone detection
        - **Shoulder Fracture**: Fractures in the shoulder region
        - **Wrist Positive**: Fractures in the wrist area
        
        ### ⚠️ Important Disclaimer
        This application is for **educational and research purposes only**. 
        It should **NOT** be used for actual medical diagnosis without proper 
        validation and regulatory approval.
        
        ### 📚 Dataset Citation
        Bone Fracture Detection - Computer Vision Project  
        DOI: 10.13140/RG.2.2.14400.34569  
        ResearchGate: https://www.researchgate.net/publication/382268240_Bone_Fracture_Detection_Computer_Vision_Project
        """)

if __name__ == "__main__":
    main()
