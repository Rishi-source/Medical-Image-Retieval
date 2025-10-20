from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image

# Import your retrieval system (assuming the previous code is saved as retrieval_system.py)
# from retrieval_system import MedicalImageRetrieval

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Initialize retrieval system and matcher
retrieval_system = None
matcher = None
visualizer = None

def init_system():
    """Initialize the retrieval system"""
    global retrieval_system, matcher, visualizer
    from retrieval_system import MedicalImageRetrieval
    from src.matching import ImageMatcher
    from src.visualize import MatchVisualizer
    import os
    
    retrieval_system = MedicalImageRetrieval()
    
    # Initialize matcher and visualizer
    try:
        matcher = ImageMatcher()
        visualizer = MatchVisualizer()
        print("✓ Matching system initialized")
    except Exception as e:
        print(f"⚠️  Matching system failed to initialize: {e}")
        print("   Point-to-point matching will not be available")
    
    # Check if index exists
    if os.path.exists("medical_index/index.faiss"):
        print("✓ Loading pre-built index...")
        retrieval_system.load_index("medical_index")
        print(f"✓ Index loaded with {len(retrieval_system.image_paths)} images")
    else:
        print("⚠️  No index found!")
        print("Please run: python3 build_index.py")
        print("This will create the index from your dataset folder.")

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
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and search"""
    # Check if system is initialized
    if retrieval_system is None or retrieval_system.index is None:
        return jsonify({
            'error': 'Index not loaded. Please run: python3 build_index.py'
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
            # Get number of results requested
            top_k = int(request.form.get('top_k', 5))
            
            # Search for similar images
            results = retrieval_system.search_similar(filepath, top_k=top_k)
            
            # Prepare response with base64 encoded images
            response_data = {
                'query_image': image_to_base64(filepath),
                'results': []
            }
            
            for result in results:
                response_data['results'].append({
                    'image': image_to_base64(result['image_path']),
                    'similarity': f"{result['similarity_score']:.4f}",
                    'filename': result['metadata']['filename'],
                    'modality': result['metadata']['modality']
                })
            
            return jsonify(response_data)
            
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

@app.route('/build_index', methods=['POST'])
def build_index():
    """Endpoint to build index from uploaded dataset"""
    data = request.json
    dataset_path = data.get('dataset_path')
    
    if not dataset_path or not os.path.exists(dataset_path):
        return jsonify({'error': 'Invalid dataset path'}), 400
    
    try:
        global retrieval_system
        retrieval_system = MedicalImageRetrieval()
        retrieval_system.build_index(dataset_path, "medical_index")
        
        return jsonify({
            'message': 'Index built successfully',
            'num_images': len(retrieval_system.image_paths)
        })
    except Exception as e:
        return jsonify({'error': f'Error building index: {str(e)}'}), 500

if __name__ == '__main__':
    # Create upload directory
    os.makedirs('uploads', exist_ok=True)
    
    # Initialize system (load pre-built index)
    init_system()
    
    # Run Flask app on port 5001 (avoiding macOS AirPlay on 5000)
    print("\n" + "="*60)
    print("🚀 Medical Image Retrieval System Starting...")
    print("="*60)
    print("\n📍 Open your browser and go to: http://localhost:5001")
    print("\n" + "="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5001)
