import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
import time

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.emotion_detection.emotion_mapping import map_emotion_to_mood
from src.emotion_detection.emotion_smoother import EmotionSmoother
from src.recommender.song_recommender import SongRecommender
from src.recommender.movie_recommender import MovieRecommender

if 'mood' not in st.session_state:
    st.session_state.mood = "Neutral"
if 'last_mood' not in st.session_state:
    st.session_state.last_mood = None
if 'song_recommendations' not in st.session_state:
    st.session_state.song_recommendations = None
if 'movie_recommendations' not in st.session_state:
    st.session_state.movie_recommendations = None
if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False
if 'cap' not in st.session_state:
    st.session_state.cap = None

MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_cnn.h5")
HAAR_PATH  = os.path.join(BASE_DIR, "data", "external", "haarcascade_frontalface_default.xml")

SONGS_PATH  = os.path.join(BASE_DIR, "data", "raw", "songs_metadata.csv")
MOVIES_PATH = os.path.join(BASE_DIR, "data", "raw", "movies_metadata.csv")

@st.cache_resource
def load_models():
    model = load_model(MODEL_PATH)
    face_cascade = cv2.CascadeClassifier(HAAR_PATH)
    smoother = EmotionSmoother(window_size=7)
    song_rec = SongRecommender(SONGS_PATH)
    movie_rec = MovieRecommender(MOVIES_PATH)
    return model, face_cascade, smoother, song_rec, movie_rec

model, face_cascade, smoother, song_rec, movie_rec = load_models()

emotion_map = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

st.set_page_config(page_title="Mood Based Recommendation", layout="wide", page_icon="😊")

st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 2rem;
    }
    .mood-display {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .recommendation-section {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1.5rem;
        border-left: 4px solid #667eea;
    }
    .stDataFrame {
        font-size: 0.9rem;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header"><h1>😊 Real-Time Mood Detection & Recommendation System</h1></div>', unsafe_allow_html=True)

col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 4])
with col_btn1:
    if st.button("🎥 Start Camera", type="primary"):
        if st.session_state.cap is None:
            st.session_state.cap = cv2.VideoCapture(0)
        st.session_state.camera_active = True
        st.rerun()

with col_btn2:
    if st.button("⏹️ Stop Camera"):
        if st.session_state.cap is not None:
            st.session_state.cap.release()
            st.session_state.cap = None
        st.session_state.camera_active = False
        st.rerun()

st.markdown("---")

col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("📹 Live Video Feed")
    frame_placeholder = st.empty()

with col2:
    st.subheader("🎵 Recommended Songs")
    song_placeholder = st.empty()
    
    st.markdown("---")
    
    st.subheader("🎬 Recommended Movies")
    movie_placeholder = st.empty()

if st.session_state.camera_active and st.session_state.cap is not None:
    max_iterations = 300
    iteration = 0
    
    while st.session_state.camera_active and st.session_state.cap is not None and iteration < max_iterations:
        ret, frame = st.session_state.cap.read()
        if not ret:
            frame_placeholder.warning("⚠️ Could not read from camera. Please check your camera connection.")
            st.session_state.camera_active = False
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        current_mood = "Neutral"
        detected_emotion = "No Face"
        
        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = face.reshape(1, 48, 48, 1)
            
            preds = model.predict(face, verbose=0)
            raw_emotion = emotion_map[np.argmax(preds)]
            stable_emotion = smoother.update(raw_emotion)
            current_mood = map_emotion_to_mood(stable_emotion)
            detected_emotion = stable_emotion
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{stable_emotion} -> {current_mood}", (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        frame_placeholder.image(frame, channels="BGR", use_container_width=True)
        
        if current_mood != st.session_state.last_mood:
            st.session_state.mood = current_mood
            st.session_state.last_mood = current_mood
            st.session_state.song_recommendations = song_rec.recommend(current_mood)
            st.session_state.movie_recommendations = movie_rec.recommend(current_mood)
        
        if st.session_state.song_recommendations is not None:
            song_placeholder.dataframe(
                st.session_state.song_recommendations,
                use_container_width=True,
                hide_index=True
            )
        
        if st.session_state.movie_recommendations is not None:
            movie_placeholder.dataframe(
                st.session_state.movie_recommendations,
                use_container_width=True,
                hide_index=True
            )
        
        iteration += 1
        time.sleep(0.033)
    
    if st.session_state.camera_active:
        st.rerun()
else:
    if st.session_state.song_recommendations is not None:
        song_placeholder.dataframe(
            st.session_state.song_recommendations,
            use_container_width=True,
            hide_index=True
        )
    
    if st.session_state.movie_recommendations is not None:
        movie_placeholder.dataframe(
            st.session_state.movie_recommendations,
            use_container_width=True,
            hide_index=True
        )
