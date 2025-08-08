from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import random
from transformers import pipeline

app = FastAPI()

# Load existing CSV file
df = pd.read_csv("C:\\Users\\LENOVO\\OneDrive\\Desktop\\EDUTECH\\edtech_adaptive_learning_dataset.csv")

# ----------- Data Models -----------

class FormInput(BaseModel):
    user_id: int
    topic: str
    time_spent: int
    quiz_score: int
    preference: str
    feedback: str
    rating: int

class FeedbackInput(BaseModel):
    feedback: str

# ----------- API Endpoints -----------

@app.post("/submit")
def form_submit(data: FormInput):
    global df
    new_data = pd.DataFrame([data.dict()])
    df = pd.concat([df, new_data], ignore_index=True)
    df.to_csv("C:\\Users\\LENOVO\\OneDrive\\Desktop\\EDUTECH\\edtech_adaptive_learning_dataset.csv", index=False)
    return {"message": "Data Submitted Successfully"}

@app.get("/get_recommend")
def recommend(userid: int):
    user = df[df["user_id"] == userid]
    if user.empty:
        return {"message": "User Not Found"}

    visited_topics = user["topic"].unique().tolist()
    all_topics = df["topic"].unique().tolist()
    not_visited = list(set(all_topics) - set(visited_topics))

    recommendations = random.sample(not_visited, k=min(3, len(not_visited)))
    return {"recommendations": recommendations}

@app.post("/feedback")
def feedback_analysis(fb: FeedbackInput):
    ml = pipeline("sentiment-analysis")
    result = ml(fb.feedback)
    return {"sentiment": result[0]}
