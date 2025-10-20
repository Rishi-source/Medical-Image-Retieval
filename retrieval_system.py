import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import faiss
import os
import pickle
from typing import List, Tuple
import json

class MedicalImageRetrieval:
    """
    Vector Similarity Framework for Medical Image Retrieval
    Based on the research paper implementation
    """
    
    def __init__(self, embedding_dim=2048):
        self.embedding_dim = embedding_dim
        
        # Use MPS on Apple Silicon, CUDA if available, else CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("✓ Using Apple Silicon GPU (MPS)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("✓ Using NVIDIA GPU (CUDA)")
        else:
            self.device = torch.device("cpu")
            print("ℹ️  Using CPU (this may be slower)")
        
        # Initialize feature extractor (ResNet-50)
        self.feature_extractor = self._build_feature_extractor()
        
        # FAISS index
        self.index = None
        self.image_paths = []
        self.metadata = []
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
    def _build_feature_extractor(self):
        """Build ResNet-50 feature extractor"""
        # Load pre-trained ResNet-50 with updated weights parameter
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        # Remove the final classification layer
        model = nn.Sequential(*list(model.children())[:-1])
        
        # Add adaptive pooling to ensure fixed output size
        model = nn.Sequential(
            model,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def extract_features(self, image_path: str) -> np.ndarray:
        """
        Extract features from a single image
        Args:
            image_path: Path to the image file
        Returns:
            Feature vector (numpy array)
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.feature_extractor(image_tensor)
        
        # Convert to numpy and normalize
        features = features.cpu().numpy().flatten()
        features = features / (np.linalg.norm(features) + 1e-8)
        
        return features
    
    def build_index(self, image_folder: str, save_path: str = "medical_index"):
        """
        Build FAISS index from a folder of medical images
        Args:
            image_folder: Path to folder containing medical images
            save_path: Path to save the index
        """
        print(f"Building index from {image_folder}...")
        
        embeddings = []
        self.image_paths = []
        self.metadata = []
        
        # Process all images in folder
        valid_extensions = {'.jpg', '.jpeg', '.png', '.dcm', '.nii'}
        
        for root, dirs, files in os.walk(image_folder):
            for file in files:
                if any(file.lower().endswith(ext) for ext in valid_extensions):
                    image_path = os.path.join(root, file)
                    
                    try:
                        # Extract features
                        features = self.extract_features(image_path)
                        embeddings.append(features)
                        self.image_paths.append(image_path)
                        
                        # Store metadata
                        self.metadata.append({
                            'filename': file,
                            'path': image_path,
                            'modality': self._infer_modality(file)
                        })
                        
                        if len(embeddings) % 100 == 0:
                            print(f"Processed {len(embeddings)} images...")
                            
                    except Exception as e:
                        print(f"Error processing {image_path}: {e}")
        
        # Convert to numpy array - ensure it's on CPU and contiguous
        embeddings = np.array(embeddings, dtype='float32')
        embeddings = np.ascontiguousarray(embeddings)
        
        print(f"\n✓ Extracted {len(embeddings)} embeddings")
        print(f"✓ Embedding shape: {embeddings.shape}")
        
        # Use simple Flat index for reliability (no clustering issues)
        print("\nBuilding Flat index (fast and reliable)...")
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        
        # Add vectors
        self.index.add(embeddings)
        
        print(f"✓ Index built with {len(embeddings)} images")
        
        # Save index and metadata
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
                'metadata': self.metadata
            }, f)
        
        print(f"Index saved to {save_path}")
    
    def load_index(self, save_path: str):
        """Load FAISS index and metadata"""
        # Load FAISS index
        self.index = faiss.read_index(os.path.join(save_path, "index.faiss"))
        
        # Load metadata
        with open(os.path.join(save_path, "metadata.pkl"), 'rb') as f:
            data = pickle.load(f)
            self.image_paths = data['image_paths']
            self.metadata = data['metadata']
        
        print(f"Index loaded from {save_path}")
    
    def search_similar(self, query_image_path: str, top_k: int = 5) -> List[Tuple[str, float, dict]]:
        """
        Search for similar medical images
        Args:
            query_image_path: Path to query image
            top_k: Number of similar images to retrieve
        Returns:
            List of tuples (image_path, similarity_score, metadata)
        """
        if self.index is None:
            raise ValueError("Index not built or loaded!")
        
        # Extract features from query image
        query_features = self.extract_features(query_image_path)
        query_features = query_features.reshape(1, -1).astype('float32')
        
        # Search in FAISS index
        # Set nprobe for search (trade-off between speed and accuracy)
        self.index.nprobe = 16
        
        distances, indices = self.index.search(query_features, top_k)
        
        # Prepare results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.image_paths):
                # Convert L2 distance to similarity score (0-1 range)
                similarity = 1 / (1 + distance)
                
                results.append({
                    'image_path': self.image_paths[idx],
                    'similarity_score': float(similarity),
                    'metadata': self.metadata[idx]
                })
        
        return results
    
    def _infer_modality(self, filename: str) -> str:
        """Infer imaging modality from filename"""
        filename_lower = filename.lower()
        
        if 'mri' in filename_lower or 't1' in filename_lower or 't2' in filename_lower:
            return 'MRI'
        elif 'ct' in filename_lower:
            return 'CT'
        elif 'pet' in filename_lower:
            return 'PET'
        else:
            return 'Unknown'


# Example usage
if __name__ == "__main__":
    # Initialize the system
    retrieval_system = MedicalImageRetrieval()
    
    # Build index from your medical image dataset
    # retrieval_system.build_index("path/to/medical/images", "medical_index")
    
    # Or load existing index
    # retrieval_system.load_index("medical_index")
    
    # Search for similar images
    # results = retrieval_system.search_similar("path/to/query/image.jpg", top_k=5)
    
    # Print results
    # for i, result in enumerate(results):
    #     print(f"\nRank {i+1}:")
    #     print(f"  Path: {result['image_path']}")
    #     print(f"  Similarity: {result['similarity_score']:.4f}")
    #     print(f"  Modality: {result['metadata']['modality']}")