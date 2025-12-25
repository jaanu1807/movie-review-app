import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
import os

# Ensure model folder exists
os.makedirs("model", exist_ok=True)

# Sample minimal dataset (TEMPORARY — just to verify)
data = {
    "review": [
        "This movie was amazing",
        "Worst movie ever",
        "I loved the acting",
        "Terrible story and direction",
        "Fantastic film",
        "Not worth watching"
    ],
    "sentiment": [
        "positive", "negative", "positive", "negative", "positive", "negative"
    ]
}

df = pd.DataFrame(data)

X = df["review"]
y = df["sentiment"]

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=200))
])

model.fit(X, y)

joblib.dump(model, "model/sentiment_model.pkl")

print("Model saved successfully")
