"""
Advanced Medical Image Retrieval System
Combines multiple state-of-the-art techniques for high accuracy
"""

import torch
import numpy as np
import faiss
import os
import pickle
from typing import List, Dict, Optional
from tqdm import tqdm

from models.medical_validator import MedicalImageValidator
from models.biomedclip_extractor import create_feature_extractor
from models.modality_detector import ModalityDetector


class AdvancedMedicalImageRetrieval:
    """
    Advanced medical image retrieval with multiple enhancements:
    - Medical image validation
    - BiomedCLIP embeddings
    - Modality-aware search
    - Advanced similarity metrics
    - Confidence thresholding
    """
    
    def __init__(self, use_biomedclip=True, similarity_threshold=0.65):
        """
        Initialize advanced retrieval system
        
        Args:
            use_biomedclip: Whether to use BiomedCLIP (recommended) or ResNet
            similarity_threshold: Minimum similarity score to return results
        """
        print("\n" + "="*60)
        print("🚀 Initializing Advanced Medical Image Retrieval System")
        print("="*60)
        
        # Initialize components
        print("\n[1/3] Loading medical image validator...")
        self.validator = MedicalImageValidator()
        
        print("[2/3] Loading feature extractor...")
        self.feature_extractor = create_feature_extractor(use_biomedclip=use_biomedclip)
        self.embedding_dim = self.feature_extractor.embedding_dim
        
        print("[3/3] Loading modality detector...")
        self.modality_detector = ModalityDetector()
        
        # Settings
        self.similarity_threshold = similarity_threshold
        
        # FAISS index and metadata
        self.index = None
        self.image_paths = []
        self.metadata = []
        
        print(f"\n✓ System initialized successfully!")
        print(f"  - Embedding dimension: {self.embedding_dim}")
        print(f"  - Similarity threshold: {self.similarity_threshold}")
        print("="*60 + "\n")
    
    def validate_query_image(self, image_path: str) -> tuple[bool, float, str]:
        """Validate that query image is a medical image"""
        return self.validator.validate(image_path)
    
    def extract_features(self, image_path: str) -> np.ndarray:
        """Extract features from a single image"""
        return self.feature_extractor.extract_features(image_path)
    
    def build_index(self, image_folder: str, save_path: str = "medical_index_advanced"):
        """
        Build advanced FAISS index from medical images
        
        Args:
            image_folder: Path to folder containing medical images
            save_path: Path to save the index
        """
        print(f"\n{'='*60}")
        print(f"📊 Building Advanced Index from: {image_folder}")
        print(f"{'='*60}\n")
        
        embeddings = []
        self.image_paths = []
        self.metadata = []
        
        # Collect all image files
        valid_extensions = {'.jpg', '.jpeg', '.png', '.dcm', '.nii'}
        all_image_paths = []
        
        for root, dirs, files in os.walk(image_folder):
            for file in files:
                if any(file.lower().endswith(ext) for ext in valid_extensions):
                    all_image_paths.append(os.path.join(root, file))
        
        print(f"Found {len(all_image_paths)} potential images\n")
        
        # Process images with validation
        print("Processing images...")
        valid_count = 0
        invalid_count = 0
        
        for image_path in tqdm(all_image_paths, desc="Extracting features"):
            try:
                # Validate image is medical
                is_medical, confidence, message = self.validator.validate(image_path)
                
                if not is_medical and confidence > 0.75:
                    # High confidence it's not medical - skip it
                    invalid_count += 1
                    if invalid_count <= 3:  # Only print first few
                        print(f"\n⚠️  Skipping non-medical image: {os.path.basename(image_path)}")
                        print(f"   Reason: {message}")
                    continue
                
                # Extract features
                features = self.extract_features(image_path)
                
                # Detect modality
                modality, modality_conf = self.modality_detector.detect(image_path)
                
                # Store
                embeddings.append(features)
                self.image_paths.append(image_path)
                self.metadata.append({
                    'filename': os.path.basename(image_path),
                    'path': image_path,
                    'modality': modality,
                    'modality_confidence': modality_conf,
                    'validation_confidence': confidence
                })
                
                valid_count += 1
                
            except Exception as e:
                print(f"\n❌ Error processing {image_path}: {e}")
        
        print(f"\n\n{'='*60}")
        print(f"✓ Feature Extraction Complete")
        print(f"{'='*60}")
        print(f"  Valid medical images: {valid_count}")
        print(f"  Skipped non-medical: {invalid_count}")
        print(f"  Embedding shape: ({len(embeddings)}, {self.embedding_dim})")
        
        # Convert to numpy array
        embeddings = np.array(embeddings, dtype='float32')
        embeddings = np.ascontiguousarray(embeddings)
        
        # Build FAISS index
        print(f"\n{'='*60}")
        print("Building FAISS Index...")
        print(f"{'='*60}\n")
        
        # Use IndexFlatIP for cosine similarity (inner product with normalized vectors)
        # Since BiomedCLIP features are already normalized
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to index
        self.index.add(embeddings)
        
        print(f"✓ Index built successfully")
        print(f"  Total images in index: {len(embeddings)}")
        print(f"  Index type: Flat Inner Product (Cosine Similarity)")
        
        # Save index
        self.save_index(save_path)
    
    def save_index(self, save_path: str):
        """Save FAISS index and metadata"""
        os.makedirs(save_path, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, os.path.join(save_path, "index.faiss"))
        
        # Save metadata
        with open(os.path.join(save_path, "metadata.pkl"), 'wb') as f:
            pickle.dump({
                'image_paths': self.image_paths,
                'metadata': self.metadata,
                'embedding_dim': self.embedding_dim,
                'similarity_threshold': self.similarity_threshold
            }, f)
        
        print(f"\n✓ Index saved to: {save_path}")
        print(f"{'='*60}\n")
    
    def load_index(self, save_path: str):
        """Load FAISS index and metadata"""
        print(f"Loading index from: {save_path}...")
        
        # Load FAISS index
        self.index = faiss.read_index(os.path.join(save_path, "index.faiss"))
        
        # Load metadata
        with open(os.path.join(save_path, "metadata.pkl"), 'rb') as f:
            data = pickle.load(f)
            self.image_paths = data['image_paths']
            self.metadata = data['metadata']
            if 'embedding_dim' in data:
                self.embedding_dim = data['embedding_dim']
            if 'similarity_threshold' in data:
                self.similarity_threshold = data['similarity_threshold']
        
        print(f"✓ Index loaded: {len(self.image_paths)} images")
    
    def search_similar(
        self, 
        query_image_path: str, 
        top_k: int = 5,
        filter_modality: Optional[str] = None,
        validate_query: bool = True
    ) -> List[Dict]:
        """
        Search for similar medical images with advanced filtering
        
        Args:
            query_image_path: Path to query image
            top_k: Number of results to return
            filter_modality: Only return images of this modality (e.g., 'CT', 'MRI')
            validate_query: Whether to validate query is medical image
            
        Returns:
            List of result dictionaries with similarity scores and metadata
        """
        if self.index is None:
            raise ValueError("Index not built or loaded!")
        
        # Validate query image
        if validate_query:
            is_medical, confidence, message = self.validator.validate(query_image_path)
            if not is_medical and confidence > 0.75:
                raise ValueError(f"Query image rejected: {message}")
        
        # Detect query modality
        query_modality, modality_conf = self.modality_detector.detect(query_image_path)
        
        # Extract features from query
        query_features = self.extract_features(query_image_path)
        query_features = query_features.reshape(1, -1).astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_features)
        
        # Search - get more candidates for filtering
        search_k = min(top_k * 5, len(self.image_paths))  # Get 5x candidates
        similarities, indices = self.index.search(query_features, search_k)
        
        # Process results
        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if idx >= len(self.image_paths):
                continue
            
            # Apply similarity threshold
            if sim < self.similarity_threshold:
                continue
            
            # Get metadata
            meta = self.metadata[idx]
            
            # Apply modality filter
            if filter_modality and meta['modality'] != filter_modality:
                continue
            
            # Prepare result
            result = {
                'image_path': self.image_paths[idx],
                'similarity_score': float(sim),
                'metadata': meta,
                'query_modality': query_modality,
                'query_modality_confidence': modality_conf
            }
            
            results.append(result)
            
            # Stop if we have enough results
            if len(results) >= top_k:
                break
        
        # If no results passed threshold, return message
        if len(results) == 0:
            print(f"⚠️  No similar images found above threshold ({self.similarity_threshold})")
        
        return results
    
    def get_index_statistics(self) -> Dict:
        """Get statistics about the indexed images"""
        if not self.metadata:
            return {}
        
        # Count by modality
        modality_counts = {}
        for meta in self.metadata:
            modality = meta['modality']
            modality_counts[modality] = modality_counts.get(modality, 0) + 1
        
        return {
            'total_images': len(self.image_paths),
            'embedding_dimension': self.embedding_dim,
            'modality_distribution': modality_counts,
            'similarity_threshold': self.similarity_threshold
        }


# Example usage
if __name__ == "__main__":
    # Initialize system
    system = AdvancedMedicalImageRetrieval(use_biomedclip=True)
    
    # Build index
    # system.build_index("dataset", "medical_index_advanced")
    
    # Or load existing index
    # system.load_index("medical_index_advanced")
    
    # Search
    # results = system.search_similar("query_image.jpg", top_k=5)
    
    # Get statistics
    # stats = system.get_index_statistics()
    # print(stats)
