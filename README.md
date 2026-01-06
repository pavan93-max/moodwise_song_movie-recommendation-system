# Mood-Based Recommendation System

A real-time emotion detection system that recommends songs and movies based on your current mood. The system uses facial expression recognition to detect emotions and provides personalized recommendations.

## Features

- 🎭 **Real-time Emotion Detection**: Uses a CNN model to detect 7 emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
- 🎵 **Song Recommendations**: Get personalized song recommendations based on your mood
- 🎬 **Movie Recommendations**: Get movie suggestions that match your current emotional state
- 📹 **Live Video Feed**: Stream video from your webcam with real-time emotion detection
- 🎨 **Modern UI**: Clean and intuitive Streamlit interface

## Project Structure

```
recommendaion system/
├── app/
│   └── streamlit_app.py          # Main Streamlit application
├── src/
│   ├── emotion_detection/
│   │   ├── emotion_mapping.py     # Maps emotions to moods
│   │   └── emotion_smoother.py   # Smooths emotion predictions
│   └── recommender/
│       ├── song_recommender.py    # Song recommendation logic
│       ├── movie_recommender.py   # Movie recommendation logic
│       ├── mood_mapper.py        # Mood profiles for songs
│       └── movie_mood_mapper.py  # Mood to genre mapping
├── models/
│   └── emotion_cnn.h5            # Trained emotion detection model
├── data/
│   ├── raw/                       # Raw data files (not in git)
│   │   ├── fer2013.csv           # Emotion dataset (287 MB - download separately)
│   │   ├── songs_metadata.csv     # Song metadata
│   │   └── movies_metadata.csv   # Movie metadata
│   └── external/
│       └── haarcascade_frontalface_default.xml  # Face detection cascade
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 03_emotion_model_training.ipynb
└── requirements.txt
```

## Prerequisites

- Python 3.8 or higher
- Webcam for emotion detection
- Git (for cloning the repository)

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/pavan93-max/moodwise_song_movie-recommendation-system.git
   cd moodwise_song_movie-recommendation-system
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv face
   ```

3. **Activate the virtual environment**
   
   On Windows:
   ```bash
   face\Scripts\activate
   ```
   
   On macOS/Linux:
   ```bash
   source face/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Download the FER2013 dataset**
   
   ⚠️ **Important**: The `fer2013.csv` file (287 MB) is not included in this repository due to GitHub's file size limits.
   
   You need to download it separately:
   - Download from [Kaggle FER2013 Dataset](https://www.kaggle.com/datasets/msambare/fer2013)
   - Place the `fer2013.csv` file in `data/raw/` directory
   
   Alternatively, you can use the model that's already trained (`models/emotion_cnn.h5`), which doesn't require the dataset for running the application.

6. **Verify data files**
   
   Ensure you have the following files in `data/raw/`:
   - `fer2013.csv` (download separately - 287 MB)
   - `songs_metadata.csv`
   - `movies_metadata.csv`

## Usage

1. **Start the Streamlit application**
   ```bash
   streamlit run app/streamlit_app.py
   ```

2. **Open your browser**
   - The app will automatically open in your default browser
   - If not, navigate to `http://localhost:8501`

3. **Use the application**
   - Click "🎥 Start Camera" to begin emotion detection
   - Position yourself in front of the camera
   - The system will detect your emotions and recommend songs and movies
   - Click "⏹️ Stop Camera" when done

## How It Works

1. **Emotion Detection**: 
   - Captures video frames from your webcam
   - Detects faces using Haar Cascade classifier
   - Processes facial regions through a CNN model
   - Maps detected emotions to moods (Cheerful, Excited, Calm, Relaxed, Neutral)

2. **Recommendation System**:
   - Songs are recommended based on energy and valence values matching your mood
   - Movies are recommended based on genre preferences for each mood
   - Recommendations update only when your mood changes (to prevent flickering)

## Model Information

- **Architecture**: CNN with 3 convolutional layers, batch normalization, and dropout
- **Training Data**: FER2013 dataset
- **Validation Accuracy**: ~59%
- **Input Size**: 48x48 grayscale images
- **Output**: 7 emotion classes

## Emotion to Mood Mapping

- **Happy** → Cheerful
- **Surprise** → Excited
- **Sad/Fear** → Calm
- **Angry/Disgust** → Relaxed
- **Neutral** → Neutral

## Technologies Used

- **Python**: Core programming language
- **Streamlit**: Web application framework
- **TensorFlow/Keras**: Deep learning framework
- **OpenCV**: Computer vision and image processing
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing

## Dataset Information

### FER2013 Dataset
- **Size**: 287 MB
- **Not included in repository**: Download separately from Kaggle
- **Purpose**: Training the emotion detection model
- **Location**: `data/raw/fer2013.csv`

### Songs Metadata
- Contains song information with energy and valence values
- Used for mood-based song recommendations

### Movies Metadata
- Contains movie information with genres, ratings, and years
- Used for mood-based movie recommendations

## Troubleshooting

### Camera not working
- Ensure your webcam is connected and not being used by another application
- Check camera permissions in your system settings

### Model file missing
- The trained model `models/emotion_cnn.h5` should be included in the repository
- If missing, you'll need to train it using `notebooks/03_emotion_model_training.ipynb`

### Import errors
- Make sure you've activated the virtual environment
- Verify all dependencies are installed: `pip install -r requirements.txt`

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.

## Author

**Pavan** - [GitHub](https://github.com/pavan93-max)

## Acknowledgments

- FER2013 dataset for emotion recognition training
- Streamlit for the amazing web framework
- OpenCV community for computer vision tools

