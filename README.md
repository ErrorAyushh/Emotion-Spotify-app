# Emotion-Spotify-app
# Emotion-Based Music Recommender 🎵🙂

This is a deep learning project where I trained a CNN model to recognize human facial expressions (like happy, sad, angry, etc.) and then recommend a music playlist based on the detected emotion using a simple Streamlit web app.

## 🚀 Features

- Real-time webcam capture
- Detects emotions using a trained CNN model
- Suggests a music playlist based on your mood
- Easy-to-use Streamlit interface

## 🧠 Model

I trained a Convolutional Neural Network (CNN) using a dataset of facial expressions. The model achieved:
✅ Final Test Accuracy: **65.21%**

## 🛠 Tech Stack

- Python 🐍
- TensorFlow / Keras
- OpenCV
- Streamlit

## 🎥 How It Works

1. Open the app with `streamlit run main.py`
2. Allow webcam access.
3. Click "Capture"
4. The app predicts your emotion.
5. A Spotify playlist (based on your mood) is suggested!

## 📦 Installation

```bash
git clone https://github.com/your-username/emotion-music-app.git
cd emotion-music-app
pip install -r requirements.txt
streamlit run main.py

