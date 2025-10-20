#!/usr/bin/env python3
"""
Build FAISS index from medical images dataset
Run this BEFORE starting the Flask app
"""

import os
import sys

# Fix OpenMP duplicate library issue on macOS
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Disable MPS for FAISS compatibility (FAISS needs CPU)
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

from retrieval_system import MedicalImageRetrieval

def main():
    # Check if dataset exists
    dataset_path = "dataset"
    
    if not os.path.exists(dataset_path):
        print(f"❌ Error: Dataset folder '{dataset_path}' not found!")
        print("\nPlease create a dataset folder with medical images:")
        print(f"  mkdir -p {dataset_path}")
        print(f"  # Then add your medical images to {dataset_path}/")
        sys.exit(1)
    
    # Count images
    image_count = 0
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.dcm')):
                image_count += 1
    
    if image_count == 0:
        print(f"❌ Error: No images found in '{dataset_path}'!")
        print("\nSupported formats: .jpg, .jpeg, .png, .dcm")
        sys.exit(1)
    
    print(f"✓ Found {image_count} images in '{dataset_path}'")
    print("\n" + "="*50)
    print("Building FAISS Index...")
    print("="*50 + "\n")
    
    # Initialize retrieval system
    system = MedicalImageRetrieval()
    
    # Build index
    system.build_index(
        image_folder=dataset_path,
        save_path="medical_index"
    )
    
    print("\n" + "="*50)
    print("✓ Index built successfully!")
    print("="*50)
    print("\nYou can now run the Flask app:")
    print("  python3 app.py")
    print("\nThen open: http://localhost:5000")

if __name__ == "__main__":
    main()