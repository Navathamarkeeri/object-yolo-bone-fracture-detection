#!/usr/bin/env python3
"""
Streamlit App Launcher for Bone Fracture Detection
==================================================

This script launches the Streamlit web application for bone fracture detection.

Usage: python launch_streamlit.py
"""

import subprocess
import sys
import os

def check_streamlit():
    """Check if Streamlit is installed."""
    try:
        import streamlit
        print("✅ Streamlit is installed")
        return True
    except ImportError:
        print("❌ Streamlit is not installed")
        return False

def install_streamlit():
    """Install Streamlit."""
    print("📦 Installing Streamlit...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit>=1.28.0"])
        print("✅ Streamlit installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install Streamlit")
        return False

def launch_app():
    """Launch the Streamlit application."""
    print("🚀 Launching Bone Fracture Detection App...")
    print("📱 The app will open in your default web browser")
    print("🌐 If it doesn't open automatically, go to: http://localhost:8501")
    print("\n⏹️  Press Ctrl+C to stop the application")
    print("=" * 60)
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error launching app: {str(e)}")

def main():
    """Main function."""
    print("🦴 Bone Fracture Detection - Streamlit Launcher")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not os.path.exists("streamlit_app.py"):
        print("❌ Error: streamlit_app.py not found!")
        print("   Please run this script from the bone_fracture_yolo_detection directory")
        return
    
    # Check Streamlit installation
    if not check_streamlit():
        if not install_streamlit():
            return
    
    # Launch the app
    launch_app()

if __name__ == "__main__":
    main()
