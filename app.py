from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
import numpy as np
import librosa
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = load_model("speech_recognization_model.keras")
emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=22050)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc = librosa.util.fix_length(mfcc, size=130, axis=1)
    mfcc = mfcc.astype("float32")

    mean = np.mean(mfcc)
    std = np.std(mfcc)
    if std == 0:
        std = 1.0

    mfcc = (mfcc - mean) / std
    mfcc = mfcc.reshape(1, 40, 130, 1)
    return mfcc

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None
    filename = None
    error = None

    if request.method == "POST":
        try:
            file = request.files["audio"]
            filename = secure_filename(file.filename)
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(file_path)

            x = extract_features(file_path)
            y = model.predict(x, verbose=0)

            prediction = emotions[int(np.argmax(y))]
            confidence = float(np.max(y)) * 100

        except Exception as e:
            error = str(e)

    return render_template("index.html",
                           prediction=prediction,
                           confidence=confidence,
                           filename=filename,
                           error=error)

if __name__ == "__main__":
    app.run(debug=True)