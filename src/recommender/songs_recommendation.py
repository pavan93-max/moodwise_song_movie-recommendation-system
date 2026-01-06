from src.recommender.song_recommender import SongRecommender


rec = SongRecommender("data/raw/songs_metadata.csv")

print("Cheerful:")
print(rec.recommend("Cheerful"))

print("\nCalm:")
print(rec.recommend("Calm"))

print("\nRelaxed:")
print(rec.recommend("Relaxed"))
