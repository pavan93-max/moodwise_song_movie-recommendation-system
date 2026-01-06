import pandas as pd
from src.recommender.movie_mood_mapper import MOOD_TO_GENRE

class MovieRecommender:
    def __init__(self, movie_csv_path: str):
        self.df = pd.read_csv(movie_csv_path)

    def recommend(self, mood: str, top_n: int = 5):
        genres = MOOD_TO_GENRE.get(mood, [])

        if not genres:
            return self.df.sample(top_n)

        filtered = self.df[self.df["genre"].isin(genres)]

        filtered = filtered.sort_values(
            by=["rating", "year"],
            ascending=False
        )

        return filtered.head(top_n)[["title", "genre", "rating", "year"]]
