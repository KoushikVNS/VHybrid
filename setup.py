#!/usr/bin/env python3
"""
Setup and validation script for the Hybrid Database project
"""

import subprocess
import sys
import os


def print_header(text):
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70 + "\n")


def check_python_version():
    """Check if Python version is 3.8+"""
    print("Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro}")
        print("   Required: Python 3.8 or higher")
        return False


def install_dependencies():
    """Install required packages"""
    print("\nInstalling dependencies...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        return False


def create_data_directory():
    """Create data directory for persistence"""
    print("\nCreating data directory...")
    os.makedirs("data", exist_ok=True)
    print("✅ Data directory created")


def test_imports():
    """Test if all required modules can be imported"""
    print("\nTesting imports...")
    required_modules = [
        "fastapi",
        "uvicorn",
        "pydantic",
        "numpy",
        "requests"
    ]
    
    success = True
    for module in required_modules:
        try:
            __import__(module)
            print(f"✅ {module}")
        except ImportError:
            print(f"❌ {module}")
            success = False
    
    return success


def print_next_steps():
    """Print instructions for next steps"""
    print_header("Setup Complete! 🎉")
    print("Next steps:\n")
    print("1. Start the server:")
    print("   python main.py")
    print("\n2. In a new terminal, load sample data:")
    print("   python load_sample_data.py")
    print("\n3. Try the demo:")
    print("   python demo.py")
    print("\n4. Or use the CLI:")
    print("   python cli.py interactive")
    print("\n5. Access API documentation:")
    print("   http://localhost:8000/docs")
    print("\nFor more information, see README.md\n")


def main():
    print_header("Hybrid Database - Setup Script")
    
    print("This script will:")
    print("  1. Check Python version")
    print("  2. Install dependencies")
    print("  3. Create necessary directories")
    print("  4. Validate installation")
    
    input("\nPress Enter to continue...")
    
    # Run setup steps
    if not check_python_version():
        print("\n⚠️  Please upgrade Python to version 3.8 or higher")
        sys.exit(1)
    
    if not install_dependencies():
        print("\n⚠️  Failed to install dependencies")
        print("Try manually: pip install -r requirements.txt")
        sys.exit(1)
    
    create_data_directory()
    
    if not test_imports():
        print("\n⚠️  Some imports failed. Please check the error messages above.")
        sys.exit(1)
    
    print_next_steps()


if __name__ == "__main__":
    main()
