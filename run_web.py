"""
═══════════════════════════════════════════════════════════════════════════════
    CREDIT CARD FRAUD DETECTION - WEB INTERFACE LAUNCHER

    This script helps you run the FastAPI backend and Streamlit frontend
    for the credit card fraud detection system.
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import subprocess
import time
import webbrowser
from pathlib import Path

def print_header():
    """Print a nice header"""
    print("=" * 80)
    print("💳 CREDIT CARD FRAUD DETECTION - WEB INTERFACE")
    print("=" * 80)
    print()

def check_requirements():
    """Check if required packages are installed (correct imports)"""
    
    package_import_map = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "streamlit": "streamlit",
        "requests": "requests",
        "pandas": "pandas",
        "numpy": "numpy",
        "scikit-learn": "sklearn",   
        "joblib": "joblib"
    }

    missing_packages = []

    for package, import_name in package_import_map.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print("❌ Missing required packages:")
        for pkg in missing_packages:
            print(f"   • {pkg}")
        print()
        print("Install with: pip install -r requirements.txt")
        return False

    print("✅ All required packages are installed")
    return True

def check_model():
    """Check if the trained model exists"""
    model_path = Path("models/model.joblib")
    if model_path.exists():
        print("✅ Trained model found")
        return True
    else:
        print("❌ Trained model not found")
        print("   Run the ML pipeline first: dvc repro")
        return False

def start_api():
    """Start the FastAPI server"""
    print("🚀 Starting FastAPI server...")
    print("   URL: http://127.0.0.1:8000")
    print("   Docs: http://127.0.0.1:8000/docs")
    print()

    # Start API in background
    api_process = subprocess.Popen([
        sys.executable, "-m", "uvicorn",
        "api:app",
        "--reload",
        "--host", "127.0.0.1",
        "--port", "8000"
    ])

    # Wait a bit for API to start
    time.sleep(3)

    # Check if API is running
    try:
        import requests
        response = requests.get("http://127.0.0.1:8000/health", timeout=5)
        if response.status_code == 200:
            print("✅ FastAPI server started successfully")
            return api_process
        else:
            print("❌ FastAPI server failed to start properly")
            api_process.terminate()
            return None
    except:
        print("❌ FastAPI server failed to start")
        api_process.terminate()
        return None

def start_streamlit():
    """Start the Streamlit app"""
    print("🎨 Starting Streamlit app...")
    print("   URL: http://localhost:8501")
    print()

    # Start Streamlit in background
    streamlit_process = subprocess.Popen([
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.headless", "true",
        "--server.address", "127.0.0.1",
        "--server.port", "8501"
    ])

    # Wait a bit for Streamlit to start
    time.sleep(5)

    print("✅ Streamlit app started successfully")
    return streamlit_process

def open_browser(url, delay=2):
    """Open URL in browser after delay"""
    time.sleep(delay)
    try:
        webbrowser.open(url)
        print(f"🌐 Opened {url} in browser")
    except:
        print(f"ℹ️  Please open {url} in your browser")

def main():
    print_header()

    # Check requirements
    if not check_requirements():
        return

    # Check model
    if not check_model():
        return

    print("🎯 Starting web interface...")
    print()

    # Start API
    api_process = start_api()
    if not api_process:
        print("❌ Failed to start API. Exiting.")
        return

    # Start Streamlit
    streamlit_process = start_streamlit()
    if not streamlit_process:
        print("❌ Failed to start Streamlit. Stopping API.")
        api_process.terminate()
        return

    print()
    print("=" * 80)
    print("🎉 WEB INTERFACE SUCCESSFULLY STARTED!")
    print("=" * 80)
    print()
    print("📱 Available Interfaces:")
    print("   • Streamlit App: http://localhost:8501")
    print("   • FastAPI Docs:  http://127.0.0.1:8000/docs")
    print("   • FastAPI JSON:  http://127.0.0.1:8000/openapi.json")
    print()
    print("💡 Usage Tips:")
    print("   • Use the Streamlit app for easy fraud detection")
    print("   • Check API docs for programmatic access")
    print("   • Both interfaces work with the same ML model")
    print()
    print("🛑 To stop: Press Ctrl+C")
    print()

    # Open browser to Streamlit
    open_browser("http://localhost:8501")

    try:
        # Keep running until user stops
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print()
        print("🛑 Shutting down...")
        api_process.terminate()
        streamlit_process.terminate()
        print("✅ All services stopped. Goodbye!")

if __name__ == "__main__":
    main()