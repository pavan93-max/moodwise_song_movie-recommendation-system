EMOTION_TO_MOOD = {
    "Happy": "Cheerful",
    "Surprise": "Excited",

    "Sad": "Calm",
    "Fear": "Calm",

    "Angry": "Relaxed",
    "Disgust": "Relaxed",

    "Neutral": "Neutral"
}

def map_emotion_to_mood(emotion: str) -> str:
    return EMOTION_TO_MOOD.get(emotion, "Neutral")