from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from werkzeug.utils import secure_filename
from PIL import Image

app = Flask(__name__)
model = load_model('model.h5')  # Ensure this file exists

UPLOAD_FOLDER = 'static'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/project', methods=['GET', 'POST'])
def predict():
    prediction = None
    if request.method == 'POST':
        file = request.files.get('image')
        if file and file.filename != '':
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            try:
                # Load & preprocess image
                img = Image.open(filepath).convert('RGB').resize((224, 224))
                img_array = image.img_to_array(img) / 255.0
                img_array = np.expand_dims(img_array, axis=0)

                # Predict
                pred = model.predict(img_array)

                # Handle different model output shapes
                if pred.shape[-1] == 1:  # Binary classification
                    prediction = 'Cat 🐱' if pred[0][0] > 0.5 else 'Dog 🐶'
                else:  # Multi-class classification
                    class_index = np.argmax(pred[0])
                    prediction = f"Class {class_index}"

            finally:
                # Safely remove uploaded image after processing
                if os.path.exists(filepath):
                    os.remove(filepath)

    return render_template('project.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
