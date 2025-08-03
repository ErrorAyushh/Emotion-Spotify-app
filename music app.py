import streamlit as st
import cv2
import numpy as np
from keras.models import load_model
import webbrowser
import time


model = load_model(r"C:\Users\ayush\new_emotion_model.keras")
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']


emotion_playlist_map = {
    "Happy": "https://open.spotify.com/playlist/37i9dQZF1DXdPec7aLTmlC",
    "Sad": "https://open.spotify.com/playlist/37i9dQZF1DWVrtsSlLKzro",
    "Angry": "https://open.spotify.com/playlist/37i9dQZF1DWZHw6kKrcp5L",
    "Surprise": "https://open.spotify.com/playlist/37i9dQZF1DX1tyCD9QhIWF",
    "Neutral": "https://open.spotify.com/playlist/37i9dQZF1DX4WYpdgoIcn6",
    "Fear": "https://open.spotify.com/playlist/37i9dQZF1DWUvZBXGjNCU4",
    "Disgust": "https://open.spotify.com/playlist/37i9dQZF1DX4Y4Y3zFkxTE"
}


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


st.title("🎭 Emotion Detection + Spotify Playlist 🎵")
st.markdown("Detect your emotion from webcam and open a matching Spotify playlist!")

if 'detected_emotion' not in st.session_state:
    st.session_state.detected_emotion = None
if 'capture' not in st.session_state:
    st.session_state.capture = False

FRAME_WINDOW = st.image([])


start_camera = st.checkbox("Start Camera")
if st.button("📸 Capture & Predict Emotion"):
    st.session_state.capture = True


if start_camera:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Webcam not accessible.")
    else:
        while True:
            ret, frame = cap.read()
            if not ret:
                st.warning("Failed to grab frame.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_resized = cv2.resize(roi_gray, (48, 48))
                roi_expanded = np.expand_dims(roi_resized, axis=0)
                roi_expanded = np.expand_dims(roi_expanded, axis=-1)
                roi_expanded = roi_expanded / 255.0

                prediction = model.predict(roi_expanded)
                emotion_index = int(np.argmax(prediction))

                detected_emotion = emotion_labels[emotion_index]

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, detected_emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (255, 0, 0), 2, cv2.LINE_AA)

                if st.session_state.capture:
                    st.session_state.detected_emotion = detected_emotion

            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if st.session_state.capture:
                time.sleep(2)
                break

        cap.release()
else:
    st.warning("Tick the box above to activate the webcam.")


if st.session_state.detected_emotion:
    st.success(f"Detected Emotion: **{st.session_state.detected_emotion}**")
    playlist_url = emotion_playlist_map.get(st.session_state.detected_emotion)
    if playlist_url:
        st.markdown(f"[🎵 Open Playlist]({playlist_url})")
        if st.button("▶️ Open in Browser"):
            webbrowser.open(playlist_url)
