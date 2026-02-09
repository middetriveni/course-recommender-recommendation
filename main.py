
from fastapi import FastAPI
import pickle

app = FastAPI()

with open("model/recommender_model.pkl", "rb") as f:
    model = pickle.load(f)

df = model["df"]
similarity = model["similarity"]

def recommend(course_name):
    idx = df[df["course_name"].str.lower() == course_name.lower()].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:6]
    rec = [df.iloc[i[0]]["course_name"] for i in scores]
    return rec

@app.get("/")
def home():
    return {"message": "Online Course Recommendation API Ready"}

@app.get("/recommend/{course_name}")
def get_recommendations(course_name: str):
    try:
        return {"recommendations": recommend(course_name)}
    except:
        return {"error": "Course not found"}
