import ast
import streamlit as st
import pandas as pd
import numpy as np
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.porter import PorterStemmer
import nltk

nltk.download('punkt', quiet=True)

ps = PorterStemmer()


def _convert_to_list(obj):
    return [i['name'] for i in ast.literal_eval(obj)]


def _get_top3_names(obj):
    return [i['name'] for i in ast.literal_eval(obj)[:3]]


def _find_director(obj):
    return [i['name'] for i in ast.literal_eval(obj) if i['job'] == 'Director']


def _stem(text):
    return " ".join([ps.stem(w) for w in text.split()])


@st.cache_resource(show_spinner="Building recommendation model...")
def load_data():
    movies_data = pd.read_csv("data/tmdb_5000_movies.csv")
    credits_data = pd.read_csv("data/tmdb_5000_credits.csv")

    df = movies_data.merge(credits_data, on='title')
    df = df[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    df.dropna(inplace=True)

    df['genres'] = df['genres'].apply(_convert_to_list)
    df['keywords'] = df['keywords'].apply(_convert_to_list)
    df['cast'] = df['cast'].apply(_get_top3_names)
    df['crew'] = df['crew'].apply(_find_director)
    df['overview'] = df['overview'].apply(lambda x: x.split())

    for col in ['genres', 'keywords', 'cast', 'crew']:
        df[col] = df[col].apply(lambda x: [i.replace(" ", "") for i in x])

    df['tags'] = df['cast'] + df['crew'] + df['keywords'] + df['genres'] + df['overview']

    new_df = df[['movie_id', 'title', 'tags']].copy()
    new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x).lower())
    new_df['tags'] = new_df['tags'].apply(_stem)

    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(new_df['tags']).toarray()
    sim = cosine_similarity(vectors)

    return new_df, sim


movies, similarity = load_data()


def fetch_poster(movie_id):
    url = "https://api.themoviedb.org/3/movie/{}?api_key=8265bd1679663a7ea12ac168da84d2e8&language=en-US".format(movie_id)
    data = requests.get(url)
    data = data.json()
    poster_path = data.get('poster_path')
    if poster_path:
        return "https://image.tmdb.org/t/p/w500/" + poster_path
    return "https://via.placeholder.com/500x750?text=No+Image"


def recommend(movie):
    index = movies[movies['title'] == movie].index[0]
    distances = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1])
    recommended_movie_names = []
    recommended_movie_posters = []
    for i in distances[1:6]:
        movie_id = movies.iloc[i[0]].movie_id
        recommended_movie_posters.append(fetch_poster(movie_id))
        recommended_movie_names.append(movies.iloc[i[0]].title)

    return recommended_movie_names, recommended_movie_posters


st.title("Movie Recommendation System")
movie_list = movies['title'].values
selected_movie_name = st.selectbox("Pick one", movie_list)

if st.button('Show Recommendation'):
    recommended_movie_names, recommended_movie_posters = recommend(selected_movie_name)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.text(recommended_movie_names[0])
        st.image(recommended_movie_posters[0])
    with col2:
        st.text(recommended_movie_names[1])
        st.image(recommended_movie_posters[1])
    with col3:
        st.text(recommended_movie_names[2])
        st.image(recommended_movie_posters[2])
    with col4:
        st.text(recommended_movie_names[3])
        st.image(recommended_movie_posters[3])
    with col5:
        st.text(recommended_movie_names[4])
        st.image(recommended_movie_posters[4])

