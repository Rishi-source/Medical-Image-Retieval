from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image

from retrieval_system_advanced import AdvancedMedicalImageRetrieval

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Initialize advanced retrieval system and matcher
retrieval_system = None
matcher = None
visualizer = None

def init_system():
    """Initialize the advanced retrieval system"""
    global retrieval_system, matcher, visualizer
    
    retrieval_system = AdvancedMedicalImageRetrieval(
        use_biomedclip=True,  # Use BiomedCLIP for best accuracy
        similarity_threshold=0.65
    )
    
    # Initialize matcher and visualizer
    try:
        from src.matching import ImageMatcher
        from src.visualize import MatchVisualizer
        matcher = ImageMatcher()
        visualizer = MatchVisualizer()
        print("✓ Matching system initialized")
    except Exception as e:
        print(f"⚠️  Matching system failed to initialize: {e}")
        print("   Point-to-point matching will not be available")
    
    # Check if advanced index exists
    if os.path.exists("medical_index_advanced/index.faiss"):
        print("✓ Loading advanced index...")
        retrieval_system.load_index("medical_index_advanced")
        print(f"✓ Index loaded with {len(retrieval_system.image_paths)} images")
        
        # Print statistics
        stats = retrieval_system.get_index_statistics()
        print(f"\n📊 Index Statistics:")
        print(f"  Total images: {stats['total_images']}")
        print(f"  Embedding dimension: {stats['embedding_dimension']}")
        print(f"  Modality distribution: {stats['modality_distribution']}")
    else:
        print("⚠️  No advanced index found!")
        print("Please run: python3 build_index_advanced.py")
        print("This will create the advanced index with BiomedCLIP.")

def allowed_file(filename):
    """Check if file extension is allowed"""
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'nii'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def image_to_base64(image_path):
    """Convert image to base64 for web display"""
    try:
        with Image.open(image_path) as img:
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize for display
            img.thumbnail((400, 400))
            
            buffered = BytesIO()
            img.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            return f"data:image/jpeg;base64,{img_str}"
    except Exception as e:
        print(f"Error converting image: {e}")
        return None

@app.route('/')
def index():
    """Main page"""
    # Get statistics for display
    stats = None
    if retrieval_system and retrieval_system.index:
        stats = retrieval_system.get_index_statistics()
    return render_template('index_advanced.html', stats=stats)

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and search"""
    # Check if system is initialized
    if retrieval_system is None or retrieval_system.index is None:
        return jsonify({
            'error': 'Advanced index not loaded. Please run: python3 build_index_advanced.py'
        }), 503
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        # Save uploaded file
        filename = secure_filename(file.filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Validate image is medical
            is_medical, val_confidence, val_message = retrieval_system.validate_query_image(filepath)
            
            if not is_medical and val_confidence > 0.75:
                return jsonify({
                    'error': f'Image rejected: {val_message}',
                    'validation_confidence': val_confidence,
                    'is_medical': False
                }), 400
            
            # Get parameters
            top_k = int(request.form.get('top_k', 5))
            filter_modality = request.form.get('filter_modality', None)
            
            if filter_modality == 'All' or filter_modality == '':
                filter_modality = None
            
            # Search for similar images
            results = retrieval_system.search_similar(
                filepath, 
                top_k=top_k,
                filter_modality=filter_modality,
                validate_query=False  # Already validated above
            )
            
            # Prepare response with base64 encoded images
            response_data = {
                'query_image': image_to_base64(filepath),
                'validation': {
                    'is_medical': is_medical,
                    'confidence': val_confidence,
                    'message': val_message
                },
                'results': []
            }
            
            # Add query modality info
            if results:
                response_data['query_modality'] = results[0].get('query_modality', 'Unknown')
                response_data['query_modality_confidence'] = results[0].get('query_modality_confidence', 0.0)
            
            for result in results:
                response_data['results'].append({
                    'image': image_to_base64(result['image_path']),
                    'similarity': f"{result['similarity_score']:.4f}",
                    'similarity_percentage': f"{result['similarity_score'] * 100:.1f}",
                    'filename': result['metadata']['filename'],
                    'modality': result['metadata']['modality'],
                    'modality_confidence': f"{result['metadata']['modality_confidence']:.2f}"
                })
            
            # Add warning if no results
            if len(results) == 0:
                response_data['warning'] = f"No similar images found above threshold ({retrieval_system.similarity_threshold})"
            
            return jsonify(response_data)
            
        except ValueError as e:
            # Validation error
            return jsonify({'error': str(e)}), 400
        except Exception as e:
            return jsonify({'error': f'Error processing image: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/match', methods=['POST'])
def match_images():
    """Endpoint for point-to-point matching"""
    if matcher is None:
        return jsonify({'error': 'Matching system not initialized'}), 503
    
    data = request.json
    query_path = data.get('query_path')
    result_path = data.get('result_path')
    conf_threshold = float(data.get('conf_threshold', 0.2))
    
    if not query_path or not result_path:
        return jsonify({'error': 'Missing image paths'}), 400
    
    if not os.path.exists(query_path) or not os.path.exists(result_path):
        return jsonify({'error': 'Image files not found'}), 404
    
    try:
        # Perform matching
        match_data = matcher.match_images(query_path, result_path, conf_threshold)
        
        # Generate visualizations
        visualizations = visualizer.generate_visualizations(
            query_path, 
            result_path, 
            match_data['top_50']
        )
        
        return jsonify({
            'success': True,
            'matches': match_data['all_matches'],
            'top_50': match_data['top_50'],
            'statistics': match_data['statistics'],
            'visualizations': visualizations,
            'image_sizes': {
                'query': match_data['image1_size'],
                'result': match_data['image2_size']
            }
        })
    
    except Exception as e:
        return jsonify({'error': f'Error matching images: {str(e)}'}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get index statistics"""
    if retrieval_system and retrieval_system.index:
        stats = retrieval_system.get_index_statistics()
        return jsonify(stats)
    return jsonify({'error': 'Index not loaded'}), 404

if __name__ == '__main__':
    # Create upload directory
    os.makedirs('uploads', exist_ok=True)
    
    # Initialize system
    init_system()
    
    # Run Flask app
    print("\n" + "="*60)
    print("🚀 Advanced Medical Image Retrieval System Starting...")
    print("="*60)
    print("\n📍 Open your browser and go to: http://localhost:5001")
    print("\n✨ Features:")
    print("  - BiomedCLIP embeddings for superior accuracy")
    print("  - Medical image validation (rejects non-medical images)")
    print("  - Modality-aware search (CT, MRI, PET, X-ray)")
    print("  - Confidence thresholding")
    print("  - Advanced similarity metrics")
    print("\n" + "="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5001)
