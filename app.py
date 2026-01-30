import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Book Recommendation System")

# Load data
books = pd.read_csv("books.csv")
ratings = pd.read_csv("ratings.csv")

# Merge
data = ratings.merge(books, on="book_id")

# Create user-book matrix
user_book_matrix = data.pivot_table(
    index="title",
    columns="user_id",
    values="rating"
).fillna(0)

# Similarity
similarity = cosine_similarity(user_book_matrix)
similarity_df = pd.DataFrame(
    similarity,
    index=user_book_matrix.index,
    columns=user_book_matrix.index
)

st.title("📚 Book Recommendation System")
st.write("Enter a book you liked, and get similar recommendations.")

book_name = st.selectbox(
    "Select a book you have read",
    user_book_matrix.index
)

if st.button("Recommend"):
    scores = similarity_df[book_name].sort_values(ascending=False)
    recommendations = scores.iloc[1:6]

    st.subheader("📖 Recommended Books")
    for book in recommendations.index:
        st.write("✅", book)
