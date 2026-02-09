---
title: Movie Recommender
emoji: 🎬
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: "4.0.0"
app_file: app.py
pinned: false
license: mit
---

# Movie Recommender

A hybrid movie recommendation system combining collaborative filtering (SVD),
content-based filtering (TF-IDF), and a natural language chat interface.
Built on MovieLens 25M data enriched with TMDb metadata.

'filtered_ratings.csv'
| Feature                     | Derived From            | Description                                                                                         |
| --------------------------- | ----------------------- | --------------------------------------------------------------------------------------------------- |
| **userId**                  | MovieLens `ratings.csv` | Unique identifier for the user who submitted the rating                                             |
| **movieId**                 | MovieLens `ratings.csv` | Original MovieLens identifier for the rated movie (foreign key to movie metadata)                   |
| **rating**                  | MovieLens `ratings.csv` | Explicit user rating for the movie (0.5–5.0 scale in 0.5 increments)                                |
| **timestamp**               | MovieLens `ratings.csv` | UNIX timestamp (seconds) indicating when the rating was submitted                                   |
| **datetime** *(derived)*    | `timestamp`             | Converted timestamp to UTC datetime for temporal analysis *(used during processing, not persisted)* |
| **rating_year** *(derived)* | `datetime`              | Calendar year in which the rating was given *(used for analysis / filtering)*                       |



'movies_metadata.csv' 
| Feature | Derived From | Description |
|---------|--------------|-------------|
| **movieId** | MovieLens `movies.csv` | Original MovieLens identifier for the movie |
| **tmdbId** | MovieLens `links.csv` | The Movie Database (TMDb) identifier used to fetch additional data |
| **imdbId** | MovieLens `links.csv` | Internet Movie Database (IMDb) identifier |
| **title** | TMDb API (`details.get('title')`) | Official movie title from TMDb |
| **year** | TMDb API (`details.get('release_date')`) | Release year extracted from the full release date (first 4 characters) |
| **genres** | TMDb API (`details.get('genres')`) | List of genre names (e.g., Action, Comedy, Drama) |
| **director** | TMDb API (`details.get('credits')` → crew) | List of director names (filtered where job == 'Director') |
| **cast** | TMDb API (`details.get('credits')` → cast) | List of top 10 cast member names |
| **overview** | TMDb API (`details.get('overview')`) | Movie plot summary/description |
| **vote_average** | TMDb API (`details.get('vote_average')`) | Average user rating on TMDb (typically 0-10 scale) |
| **popularity** | TMDb API (`details.get('popularity')`) | TMDb popularity score (algorithmic metric) |
| **keywords** | TMDb API (`details.get('keywords')`) | List of keyword tags associated with the movie |

**Data Sources:**
- **MovieLens datasets** (`ml-32m`): Provides the base movie catalog and linking IDs. Includes enriching user data. 
- **TMDb API**: Provides all the rich metadata (genres, cast, crew, ratings, keywords, etc.)

**Note:** The code filters for movies from year 2000 onwards and only processes movies that have a valid TMDb ID.


## Setup Instructions

### Environment Setup
1. Set up Python virtual environment:
```bash
   python -m venv venv
```

2. Activate virtual environment:
```bash
   source venv/bin/activate
```

3. Install dependencies using `uv`:
```bash
   # Install uv (if not already installed)
   curl -LsSf https://astral.sh/uv/install.sh | sh
   
   # Sync dependencies
   uv sync
```

#### TMDb API (Required)
1. Go to https://www.themoviedb.org/settings/api
2. Sign up and request API key (free)
3. Add to `.env` file:
```
   TMDB_API_KEY=your_key_here
```


## Project Structure
```
movie-recommender/
├── data/
│   ├── raw/              # Raw downloaded data
│   ├── processed/        # Cleaned data
│   └── user/             # Your ratings
├── notebooks/            # Jupyter notebooks for exploration
├── src/
│   ├── data_collection.py
│   ├── data_processing.py
│   ├── recommender.py
│   ├── utils.py
│   └── config.py
├── app.py               # Streamlit app
├── pyproject.toml
├── .env                 # API keys (gitignored)
├── .gitignore
└── README.md
```


Personal thoughts: 
Runtime 
budget
revenue 
production companies 
spoken_languages 
tagline 
status 
adult 
video
vote_count 

writers 
cinematography 
cast_gender_distribution 
cast_popularity 

reviews --> weigh it higher if it has higher reviews 
poster_path 
psoter-url 
streaming company 