#!/usr/bin/env python3
"""
Build Advanced FAISS Index for Medical Images
Uses BiomedCLIP and advanced validation techniques
"""

import os
import sys
import argparse

# Fix OpenMP duplicate library issue on macOS
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from retrieval_system_advanced import AdvancedMedicalImageRetrieval


def main():
    parser = argparse.ArgumentParser(description='Build advanced medical image retrieval index')
    parser.add_argument('--dataset', type=str, default='dataset',
                        help='Path to dataset folder (default: dataset)')
    parser.add_argument('--output', type=str, default='medical_index_advanced',
                        help='Output path for index (default: medical_index_advanced)')
    parser.add_argument('--no-biomedclip', action='store_true',
                        help='Use ResNet-50 instead of BiomedCLIP')
    parser.add_argument('--threshold', type=float, default=0.65,
                        help='Similarity threshold (default: 0.65)')
    
    args = parser.parse_args()
    
    # Check if dataset exists
    if not os.path.exists(args.dataset):
        print(f"❌ Error: Dataset folder '{args.dataset}' not found!")
        print("\nPlease create a dataset folder with medical images:")
        print(f"  mkdir -p {args.dataset}")
        print(f"  # Then add your medical images to {args.dataset}/")
        sys.exit(1)
    
    # Count images
    image_count = 0
    for root, dirs, files in os.walk(args.dataset):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.dcm', '.nii')):
                image_count += 1
    
    if image_count == 0:
        print(f"❌ Error: No images found in '{args.dataset}'!")
        print("\nSupported formats: .jpg, .jpeg, .png, .dcm, .nii")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"🏥 Advanced Medical Image Index Builder")
    print(f"{'='*60}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Output: {args.output}")
    print(f"  Images found: {image_count}")
    print(f"  Using BiomedCLIP: {not args.no_biomedclip}")
    print(f"  Similarity threshold: {args.threshold}")
    print(f"{'='*60}\n")
    
    # Initialize advanced retrieval system
    system = AdvancedMedicalImageRetrieval(
        use_biomedclip=not args.no_biomedclip,
        similarity_threshold=args.threshold
    )
    
    # Build index
    try:
        system.build_index(
            image_folder=args.dataset,
            save_path=args.output
        )
        
        # Print statistics
        stats = system.get_index_statistics()
        print(f"\n{'='*60}")
        print("📊 Index Statistics")
        print(f"{'='*60}")
        print(f"  Total images indexed: {stats['total_images']}")
        print(f"  Embedding dimension: {stats['embedding_dimension']}")
        print(f"  Modality distribution:")
        for modality, count in stats['modality_distribution'].items():
            percentage = (count / stats['total_images']) * 100
            print(f"    - {modality}: {count} ({percentage:.1f}%)")
        print(f"{'='*60}\n")
        
        print("✅ SUCCESS! Advanced index built successfully!\n")
        print("You can now run the Flask app:")
        print("  python3 app_advanced.py")
        print("\nThen open: http://localhost:5001\n")
        
    except Exception as e:
        print(f"\n❌ Error building index: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
