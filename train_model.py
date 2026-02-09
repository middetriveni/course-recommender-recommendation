
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

df = pd.read_excel("data/online_course_recommendation_v2.xlsx")
df.fillna("", inplace=True)

df["combined"] = (
    df["course_name"] + " " +
    df["instructor"] + " " +
    df["difficulty_level"] + " " +
    df["study_material_available"] + " " +
    df["certification_offered"]
)

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["combined"])
similarity = cosine_similarity(tfidf_matrix)

model = {"df": df, "similarity": similarity, "tfidf": tfidf}

with open("model/recommender_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved to model/recommender_model.pkl")
