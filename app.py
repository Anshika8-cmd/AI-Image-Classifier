from flask import Flask, request, jsonify
from flask_cors import CORS  # Import CORS
import tensorflow as tf
from PIL import Image
import numpy as np
import io

# Initialize the Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load your trained model
MODEL_PATH = 'intel_image_classifier.h5'
model = tf.keras.models.load_model(MODEL_PATH)

# IMPORTANT: The class names must match the order the model learned them.
# The flow_from_directory function learns them in alphabetical order.
CLASS_NAMES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

# Function to prepare the image
def prepare_image(image, target_size):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)
    image_array = np.array(image)
    # Add a batch dimension and normalize
    image_array = np.expand_dims(image_array, axis=0)
    image_array = image_array / 255.0
    return image_array

# Define the prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected for uploading'}), 400

    if file:
        try:
            # Read the image file from the request
            img_bytes = file.read()
            image = Image.open(io.BytesIO(img_bytes))
            
            # Prepare the image for the model
            prepared_image = prepare_image(image, target_size=(150, 150))
            
            # Make a prediction
            prediction = model.predict(prepared_image)
            
            # Get the class with the highest probability
            predicted_class_index = np.argmax(prediction[0])
            predicted_class_name = CLASS_NAMES[predicted_class_index]
            confidence = float(prediction[0][predicted_class_index])
            
            # Return the result as JSON
            return jsonify({
                'prediction': predicted_class_name,
                'confidence': f'{confidence:.2%}'
            })
        except Exception as e:
            return jsonify({'error': f'An error occurred: {str(e)}'}), 500

# Run the app
if __name__ == '__main__':
    app.run(debug=True)