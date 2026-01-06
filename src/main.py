import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from emotion_detection.emotion_mapping import map_emotion_to_mood
from emotion_detection.emotion_smoother import EmotionSmoother
smoother = EmotionSmoother(window_size=7)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_cnn.h5")
HAAR_PATH  = os.path.join(BASE_DIR, "data", "external", "haarcascade_frontalface_default.xml")

print("MODEL PATH:", MODEL_PATH)
print("HAAR PATH :", HAAR_PATH)

model = load_model(MODEL_PATH)
face_cascade = cv2.CascadeClassifier(HAAR_PATH)



emotion_map = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}
face_cascade = cv2.CascadeClassifier(HAAR_PATH)

cap=cv2.VideoCapture(0)

if not cap.isOpened():
    raise IOError("Cannot open webcam")

print('Press Q to quit')
while True:
    ret,frame=cap.read()
    if not ret:
        break
    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces=face_cascade.detectMultiScale(gray,1.3,5)
    for(x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        face=gray[y:y+h,x:x+w]
        try:
            face=cv2.resize(face,(48,48))
            face=face.astype('float32')/255.0
            face=face.reshape(1,48,48,1)
            preds=model.predict(face,verbose=0)
            raw_emotion = emotion_map[np.argmax(preds)]
            stable_emotion = smoother.update(raw_emotion)
            mood = map_emotion_to_mood(stable_emotion)

            cv2.putText(frame, f"Emotion: {stable_emotion}", (x, y-30),1
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

            cv2.putText(frame, f"Mood: {mood}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)


        except Exception as e:
            print("Error processing face:", e)
            continue
        
    cv2.imshow('Emotion Recognition',frame)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break
cap.release()
cv2.destroyAllWindows()