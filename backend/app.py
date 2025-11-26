from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app)

# Load model
MODEL_PATH = 'defect_model.h5'
model = load_model(MODEL_PATH)
CLASS_NAMES = ['Crazing', 'Inclusion', 'Patches', 'Pitted Surface', 'Rolled-in Scale', 'Scratches']
# Internal names for model prediction (lowercase with underscores)
INTERNAL_CLASS_NAMES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled_in_scale', 'scratches']

# Upload folder
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def get_model_input_shape():
    """Get the expected input shape from the model"""
    return model.input_shape[1:]  # Returns (height, width, channels)

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/upload', methods=['POST'])
def upload_and_predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)

    try:
        input_shape = get_model_input_shape()
        height, width, channels = input_shape
        
        print(f"[DEBUG] Model expects input shape: {input_shape}")
        
        img = Image.open(file_path)
        
        if channels == 1:
            # Grayscale
            img = img.convert('L')
        elif channels == 3:
            # RGB
            img = img.convert('RGB')
        
        img = img.resize((width, height))
        
        img_array = np.array(img, dtype=np.float32)
        
        # Normalize to [0, 1]
        img_array = img_array / 255.0
        
        if channels == 1:
            img_array = img_array.reshape(1, height, width, 1)
        else:
            img_array = img_array.reshape(1, height, width, channels)
        
        print(f"[DEBUG] Input array shape: {img_array.shape}")
        print(f"[DEBUG] Input array min/max: {img_array.min()}/{img_array.max()}")
        
        predictions = model.predict(img_array, verbose=0)
        print(f"[DEBUG] Raw predictions: {predictions[0]}")
        
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_class_idx]
        
        print(f"[DEBUG] Predicted class: {predicted_class} (index: {predicted_class_idx})")
        
        confidence_scores = {
            CLASS_NAMES[i]: round(float(predictions[0][i] * 100), 1)
            for i in range(len(CLASS_NAMES))
        }
        
        return jsonify({
            'prediction': predicted_class,
            'confidence': confidence_scores
        })
    except Exception as e:
        print(f"[ERROR] {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
