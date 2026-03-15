# Movie Recommendation System

A content-based movie recommendation system that suggests similar movies based on metadata like genres, keywords, cast, crew, and overview. Built with Python and served through a Streamlit web application.

## Demo

Select a movie from the dropdown and click **Show Recommendation** to get 5 similar movie suggestions along with their posters.

## How It Works

1. **Data Merging** — The TMDB 5000 Movies and Credits datasets are merged on the movie title.
2. **Feature Engineering** — Genres, keywords, top 3 cast members, director, and overview are extracted and combined into a single `tags` field per movie.
3. **Text Vectorization** — Tags are stemmed using Porter Stemmer and vectorized with `CountVectorizer` (bag-of-words, 5000 features, English stop words removed).
4. **Similarity Computation** — Cosine similarity is computed across all movie vectors to build a similarity matrix.
5. **Recommendation** — For a selected movie, the top 5 most similar movies are returned based on cosine similarity scores.
6. **Poster Fetching** — Movie posters are fetched from the TMDB API and displayed in the Streamlit UI.

## Project Structure

```
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── data/
│   ├── tmdb_5000_credits.csv
│   └── tmdb_5000_movies.csv
├── models/
│   ├── movies_dict_1.pkl   # Processed movie data (pickled dict)
│   └── Similarity.pkl      # Cosine similarity matrix
└── notebook/
    └── notebook.ipynb      # Data preprocessing & model building
```

## Tech Stack

- **Python 3.10**
- **Pandas / NumPy** — Data manipulation
- **scikit-learn** — CountVectorizer, cosine similarity
- **NLTK** — Porter Stemmer for text preprocessing
- **Streamlit** — Web UI
- **TMDB API** — Movie poster images

## Getting Started

### Prerequisites

- Python 3.10+
- A TMDB API key (the app uses the TMDB v3 API to fetch posters)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Netflix-Recommendation-System
   ```

2. **Create a virtual environment and activate it**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app**
   ```bash
   streamlit run app.py
   ```

The app will open in your browser at `http://localhost:8501`.

### Rebuilding the Model

If you want to regenerate the pickle files from scratch, open and run all cells in `notebook/notebook.ipynb`. The notebook reads the CSV files from `data/`, processes them, and exports:

- `models/movies_dict_1.pkl` — Processed movie DataFrame as a dictionary
- `models/Similarity.pkl` — Precomputed cosine similarity matrix

## Dataset

The project uses the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) which contains metadata for approximately 5,000 movies including genres, keywords, cast, crew, and plot overviews.
