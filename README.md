🎭 Emotion Recognition using Deep Learning (CNN)

A deep learning-based Speech Emotion Recognition (SER) system that predicts human emotions from audio recordings using a Convolutional Neural Network (CNN). The project includes a trained model, a Flask web application, and a simple user-friendly interface for emotion prediction.

📌 Project Overview

This project classifies emotions from speech by extracting MFCC (Mel Frequency Cepstral Coefficients) features from audio files and feeding them into a trained CNN model.

The trained model is integrated into a Flask web application, allowing users to upload an audio file and instantly receive the predicted emotion.

🚀 Features
🎤 Upload an audio file for prediction
🧠 CNN-based Speech Emotion Recognition
📊 MFCC feature extraction using Librosa
🌐 Simple Flask web interface
⚡ Fast real-time emotion prediction
💾 Pre-trained model included
🛠️ Tech Stack
Python
TensorFlow / Keras
Flask
Librosa
NumPy
Scikit-learn
HTML
CSS

⚙️ Installation
1. Clone the repository
git clone https://github.com/nitidesai21/emotion_recognization_speech.git
cd emotion-recognition
2. Create a virtual environment (Optional)
python -m venv venv

Activate it

Windows

venv\Scripts\activate

Mac/Linux

source venv/bin/activate
3. Install dependencies
pip install -r requirements.txt
▶️ Run the Project
python app.py

Open your browser and visit

http://127.0.0.1:5000
📊 Model Information

Model: Convolutional Neural Network (CNN)

Input: MFCC Features

Output: Predicted Emotion Class

The model extracts audio features using Librosa and predicts the corresponding emotion.

🎯 Supported Emotions

The model can classify emotions such as:

😊 Happy
😢 Sad
😠 Angry
😨 Fear
😐 Neutral
😲 Surprise
🤢 Disgust
😌 Calm

📈 Future Improvements
Live microphone prediction
Better UI/UX
Confidence score visualization
Model performance dashboard
Support for multiple audio formats
Deploy on Render or Hugging Face Spaces
