"""
ASL Sign Language Detection Web Application
A minimal Flask frontend for the ASL detection system.
"""

import os
import sys
import torch
import torch.nn as nn
from flask import Flask, render_template, request, jsonify, redirect, url_for
from werkzeug.utils import secure_filename
from PIL import Image
import base64
import io
import json

# Add src to path
sys.path.append('src')

from data.dataset import get_transforms, get_class_names
from models.asl_model import create_model
from training.trainer import get_device

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SECRET_KEY'] = 'asl_detection_secret_key'

# Create upload directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

# Global variables for model
model = None
device = None
class_names = None
transform = None

def load_model():
    """Load the ASL detection model."""
    global model, device, class_names, transform
    
    try:
        device = get_device()
        class_names = get_class_names()
        num_classes = len(class_names)
        
        # Try to load a trained model, otherwise create a new one
        model_path = 'models/best_model.pth'
        if os.path.exists(model_path):
            print(f"Loading trained model from {model_path}")
            model = create_model('resnet', num_classes, pretrained=False)
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            print("No trained model found, creating new model")
            model = create_model('resnet', num_classes, pretrained=True)
        
        model = model.to(device)
        model.eval()
        
        # Get image transforms
        transform = get_transforms(224, is_training=False)
        
        print("Model loaded successfully!")
        return True
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def predict_image(image_path):
    """Predict the ASL sign from an image."""
    global model, device, class_names, transform
    
    try:
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            # Get top 5 predictions
            top_probs, top_indices = torch.topk(probabilities, 5, dim=1)
            
            results = []
            for i, (prob, idx) in enumerate(zip(top_probs[0], top_indices[0])):
                results.append({
                    'rank': i + 1,
                    'class': class_names[idx.item()],
                    'probability': float(prob.item()),
                    'confidence': f"{prob.item()*100:.2f}%"
                })
        
        return {
            'success': True,
            'predictions': results,
            'top_prediction': results[0]
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and prediction."""
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    if file:
        try:
            # Save uploaded file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Predict
            result = predict_image(filepath)
            
            # Clean up uploaded file
            os.remove(filepath)
            
            return jsonify(result)
            
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})
    
    return jsonify({'success': False, 'error': 'Invalid file'})

@app.route('/predict_base64', methods=['POST'])
def predict_base64():
    """Handle base64 image prediction."""
    try:
        data = request.get_json()
        if 'image' not in data:
            return jsonify({'success': False, 'error': 'No image data'})
        
        # Decode base64 image
        image_data = data['image'].split(',')[1]  # Remove data:image/jpeg;base64, prefix
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Save temporarily
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp.jpg')
        image.save(temp_path)
        
        # Predict
        result = predict_image(temp_path)
        
        # Clean up
        os.remove(temp_path)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/status')
def status():
    """Check system status."""
    return jsonify({
        'model_loaded': model is not None,
        'device': str(device) if device else None,
        'num_classes': len(class_names) if class_names else 0,
        'classes': class_names[:10] if class_names else []  # Show first 10 classes
    })

if __name__ == '__main__':
    print("ASL Sign Language Detection Web App")
    print("=" * 50)
    
    # Load model
    if load_model():
        print("Starting web application...")
        print("Open your browser and go to: http://localhost:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Please check your setup.")

