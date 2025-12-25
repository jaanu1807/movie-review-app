import streamlit as st
from transformers import pipeline
import pandas as pd
import os
import requests

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Movie Review System", page_icon="🎬")

ADMIN_PASSWORD = "admin123"
DATA_FILE = "reviews.csv"
TMDB_API_KEY = "6b391b0df454e5d30e230db87ae38b90"

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

classifier = load_model()

# ---------------- LOAD DATA ----------------
if os.path.exists(DATA_FILE):
    reviews_df = pd.read_csv(DATA_FILE)
else:
    reviews_df = pd.DataFrame(columns=[
        "Name", "Suc ID", "Section", "Department",
        "Movie", "Review", "Rating", "Sentiment"
    ])

if "movies" not in st.session_state:
    st.session_state.movies = {}

# ---------------- TMDB FUNCTION ----------------
def fetch_movie_poster(movie_name):
    url = "https://api.themoviedb.org/3/search/movie"
    params = {
        "api_key": TMDB_API_KEY,
        "query": movie_name
    }

    response = requests.get(url, params=params).json()

    if response["results"]:
        poster_path = response["results"][0]["poster_path"]
        if poster_path:
            return TMDB_IMAGE_BASE + poster_path
    return None

# ---------------- SIDEBAR ----------------
menu = st.sidebar.radio("Menu", ["User Panel", "Admin Dashboard"])

# =================================================
#                   USER PANEL
# =================================================
if menu == "User Panel":

    st.title("🎬 Movie Review & Rating System")

    if not st.session_state.movies:
        st.warning("No movies available. Ask admin to add movies.")
        st.stop()

    st.subheader("🧑 Student Details")
    name = st.text_input("Enter Your Name")
    suc_id = st.text_input("Enter Your Suc ID")
    section = st.text_input("Enter Your Section")
    department = st.text_input("Enter Your Department")

    st.subheader("🎥 Movie Details")
    movie = st.selectbox("Choose Movie", list(st.session_state.movies.keys()))
    st.image(st.session_state.movies[movie], width=250)

    review_text = st.text_area("Write Your Review")
    rating = st.slider("Give Rating", 1, 5, 3)

    if st.button("Submit Review"):
        if not all([name, suc_id, section, department, review_text]):
            st.warning("All fields are mandatory")
        else:
            sentiment = classifier(review_text)[0]["label"]

            new_row = {
                "Name": name,
                "Suc ID": suc_id,
                "Section": section,
                "Department": department,
                "Movie": movie,
                "Review": review_text,
                "Rating": rating,
                "Sentiment": sentiment
            }

            reviews_df = pd.concat(
                [reviews_df, pd.DataFrame([new_row])],
                ignore_index=True
            )
            reviews_df.to_csv(DATA_FILE, index=False)
            st.success("Review saved successfully")

    # -------- DISPLAY REVIEWS --------
    st.divider()
    st.subheader("📝 Reviews")

    movie_reviews = reviews_df[reviews_df["Movie"] == movie]

    if not movie_reviews.empty:
        for _, row in movie_reviews.iterrows():
            st.markdown(f"""
**{row['Name']}** ({row['Department']} - {row['Section']})  
⭐ {row['Rating']}/5 | **{row['Sentiment']}**

> {row['Review']}
---
""")
    else:
        st.info("No reviews yet")

# =================================================
#                ADMIN DASHBOARD
# =================================================
if menu == "Admin Dashboard":

    st.title("🛠️ Admin Dashboard")
    password = st.text_input("Enter Admin Password", type="password")

    if password != ADMIN_PASSWORD:
        st.warning("Unauthorized access")
    else:
        st.subheader("➕ Add Movie (Auto Poster)")

        new_movie = st.text_input("Movie Name")

        if st.button("Fetch & Add Movie"):
            poster_url = fetch_movie_poster(new_movie)

            if not poster_url:
                st.error("Movie not found on TMDB")
            else:
                st.session_state.movies[new_movie] = poster_url
                st.image(poster_url, width=200)
                st.success("Movie added successfully")

        st.divider()

        if not reviews_df.empty:
            st.subheader("📊 Movie Summary")

            selected_movie = st.selectbox(
                "Select Movie", reviews_df["Movie"].unique()
            )
            movie_df = reviews_df[reviews_df["Movie"] == selected_movie]

            avg_rating = round(movie_df["Rating"].mean(), 2)

            if avg_rating >= 4:
                verdict = "🔥 Blockbuster"
            elif avg_rating >= 2.5:
                verdict = "🙂 Average"
            else:
                verdict = "💣 Flop"

            st.image(st.session_state.movies[selected_movie], width=200)
            st.metric("⭐ Average Rating", avg_rating)
            st.subheader(f"🎯 Verdict: {verdict}")

            st.dataframe(movie_df)
        else:
            st.info("No reviews yet")
