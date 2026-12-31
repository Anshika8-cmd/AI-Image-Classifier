# AI Image Classifier

A web app that classifies landscape images into 6 categories: buildings, forest, glacier, mountain, sea and street.

## Features
- Image upload with preview
- Prediction with confidence score
- Transfer learning with MobileNetV2 and data augmentation

## Tech Stack
Python, TensorFlow, Keras, Flask, HTML, CSS, JavaScript

## Run Locally
```
pip install flask flask-cors tensorflow pillow numpy scipy
python app.py
```
Then open `index.html` in your browser.

## Retrain the Model
Download the Intel Image Classification dataset from Kaggle into an `intel-image-dataset` folder, then run:
```
python train_model.py
```
