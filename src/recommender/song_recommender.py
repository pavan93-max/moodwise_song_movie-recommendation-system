import pandas as pd
from src.recommender.mood_mapper import MOOD_PROFILE

class SongRecommender:
    def __init__(self, song_csv_path: str):
        self.df = pd.read_csv(song_csv_path)

    def recommend(self, mood: str, top_n: int = 5):
        profile = MOOD_PROFILE.get(mood)

        if profile is None:
            return self.df.sample(top_n)

        filtered = self.df[
            (self.df["energy"].between(*profile["energy"])) &
            (self.df["valence"].between(*profile["valence"]))
        ]

        # Rank by closeness to ideal mood
        filtered["score"] = (
            filtered["energy"] + filtered["valence"]
        )

        return filtered.sort_values(
            by="score", ascending=False
        ).head(top_n)[["song", "artist"]]
