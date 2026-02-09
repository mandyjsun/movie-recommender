# src/data_collection.py

import requests
import os
import pandas as pd
import time
import logging
from datetime import datetime
from dotenv import load_dotenv
from pathlib import Path

# setup login 
log_dir = Path('logs')
log_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/data_collection_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler() 
    ]
)

logger = logging.getLogger(__name__)

# load env file with key 
load_dotenv()
TMDB_API_KEY = os.getenv('TMDB_API_KEY')
TMDB_BASE_URL = "https://api.themoviedb.org/3"

def get_movie_details(tmdb_id):
    """Fetch detailed movie info from TMDb
    
    Args:
        tmdb_id: Unique id for tMDB site 
    """
    url = f"{TMDB_BASE_URL}/movie/{tmdb_id}"
    params = {
        'api_key': TMDB_API_KEY,
        'append_to_response': 'credits,keywords'
    }
    
    try:
        response = requests.get(url, params=params)
        
        if response.status_code == 200:
            return response.json()
        elif response.status_code == 429:
            logger.warning(f"Rate limit hit for tmdb_id {tmdb_id}, waiting 10 seconds...")
            time.sleep(10)
            return get_movie_details(tmdb_id)  # Retry
        elif response.status_code == 404:
            logger.warning(f"Movie {tmdb_id} not found on TMDb")
            return None
        else:
            logger.error(f"Error fetching {tmdb_id}: Status {response.status_code}")
            return None
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Request error fetching {tmdb_id}: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error fetching {tmdb_id}: {e}")
        return None

# 
def build_movie_database(resume_from=0):
    """
    Build comprehensive movie database for 2000-2025
    
    Args:
        resume_from: Index to resume from if interrupted
    """
    logger.info("="*80)
    logger.info("Starting movie database build")
    logger.info("="*80)
    
    # Check if API key is set
    if not TMDB_API_KEY:
        logger.error("TMDB_API_KEY not found in .env file!")
        logger.error("Please create a .env file with: TMDB_API_KEY=your_key_here")
        return False
    
    logger.info(f"Using TMDb API key: {TMDB_API_KEY[:8]}...")
    
    # Load MovieLens data
    logger.info("Loading MovieLens data from data/raw/ml-32m/...")
    
    try:
        links = pd.read_csv('data/raw/ml-32m/links.csv')
        movies = pd.read_csv('data/raw/ml-32m/movies.csv')
        logger.info(f"Loaded {len(movies)} movies and {len(links)} links")
    except FileNotFoundError as e:
        logger.error(f"MovieLens files not found: {e}")
        logger.error("Please ensure files exist in data/raw/ml-32m/")
        logger.error("Expected files: movies.csv, links.csv, ratings.csv")
        return False
    
    # Merge to get movie titles with TMDb IDs
    logger.info("Merging movie data with TMDb IDs...")
    df = movies.merge(links, on='movieId', how='left')
    logger.info(f"Merged dataset has {len(df)} movies")
    
    # Filter for movies from 2000 onwards
    logger.info("Filtering for movies from 2000 onwards...")
    df['year'] = df['title'].str.extract(r'\((\d{4})\)').astype(float)
    df_recent = df[df['year'] >= 2000].copy()
    logger.info(f"Found {len(df_recent)} movies from 2000-2025")
    
    # Check for movies with TMDb IDs
    has_tmdb = df_recent['tmdbId'].notna().sum()
    logger.info(f"Movies with TMDb IDs: {has_tmdb} ({has_tmdb/len(df_recent)*100:.1f}%)")
    
    # Filter for movies with TMDb IDs
    df_recent = df_recent[df_recent['tmdbId'].notna()].copy()
    logger.info(f"Processing {len(df_recent)} movies with TMDb IDs...")
    
    # Create processed directory
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    
    # Check if we're resuming
    checkpoint_file = 'data/processed/movies_metadata_temp.csv'
    if resume_from > 0 and os.path.exists(checkpoint_file):
        logger.info(f"Resuming from index {resume_from}")
        existing_data = pd.read_csv(checkpoint_file)
        movie_details = existing_data.to_dict('records')
        logger.info(f"Loaded {len(movie_details)} existing records")
    else:
        movie_details = []
    
    # Track statistics
    success_count = 0
    error_count = 0
    start_time = time.time()
    
    logger.info(f"Fetching details from TMDb API...")
    logger.info(f"Rate limit: 40 requests per 10 seconds")
    logger.info(f"Estimated time: {len(df_recent) / (40/10) / 3600:.1f} hours")
    
    # Process movies
    processed_indices = 0
    for idx, row in df_recent.iterrows():
        # Skip if resuming and already processed
        if processed_indices < resume_from:
            processed_indices += 1
            continue
        
        tmdb_id = int(row['tmdbId'])
        
        details = get_movie_details(tmdb_id)
        
        # movie detail structure 
        if details:
            try:
                movie_data = {
                    'movieId': row['movieId'],
                    'tmdbId': row['tmdbId'],
                    'imdbId': row['imdbId'],
                    'title': details.get('title'),
                    'year': details.get('release_date', '')[:4] if details.get('release_date') else None,
                    'genres': [g['name'] for g in details.get('genres', [])],
                    'director': [c['name'] for c in details.get('credits', {}).get('crew', []) 
                                if c['job'] == 'Director'],
                    'cast': [c['name'] for c in details.get('credits', {}).get('cast', [])[:10]],
                    'overview': details.get('overview'),
                    'vote_average': details.get('vote_average'),
                    'popularity': details.get('popularity'),
                    'keywords': [k['name'] for k in details.get('keywords', {}).get('keywords', [])]
                }
                movie_details.append(movie_data)
                success_count += 1
                
            except Exception as e:
                logger.error(f"Error processing movie {tmdb_id}: {e}")
                error_count += 1
        else:
            error_count += 1
        
        processed_indices += 1
        
        # Rate limiting (40 requests per 10 seconds)
        if processed_indices % 40 == 0:
            logger.info(f"Rate limit pause (processed {processed_indices} movies)...")
            time.sleep(10)
        
        # Progress logging every 100 movies
        if processed_indices % 100 == 0:
            elapsed = time.time() - start_time
            rate = (processed_indices - resume_from) / elapsed if elapsed > 0 else 0
            remaining = len(df_recent) - processed_indices
            eta_seconds = remaining / rate if rate > 0 else 0
            eta_hours = eta_seconds / 3600
            
            logger.info("-"*80)
            logger.info(f"Progress: {processed_indices}/{len(df_recent)} ({processed_indices/len(df_recent)*100:.1f}%)")
            logger.info(f"Success: {success_count} | Errors: {error_count}")
            logger.info(f"Rate: {rate:.2f} movies/second")
            logger.info(f"Elapsed: {elapsed/60:.1f} minutes | ETA: {eta_hours:.1f} hours")
            logger.info("-"*80)
            
            # Save checkpoint
            df_temp = pd.DataFrame(movie_details)
            df_temp.to_csv(checkpoint_file, index=False)
            logger.info(f"Checkpoint saved to {checkpoint_file}")
    
    # Final save
    logger.info("="*80)
    logger.info("Saving final dataset...")
    df_final = pd.DataFrame(movie_details)
    output_file = 'data/processed/movies_metadata.csv'
    df_final.to_csv(output_file, index=False)
    
    # Summary statistics
    total_time = time.time() - start_time
    logger.info("="*80)
    logger.info("DATABASE BUILD COMPLETE!")
    logger.info("="*80)
    logger.info(f"Total movies processed: {len(df_final)}")
    logger.info(f"Successful: {success_count}")
    logger.info(f"Errors: {error_count}")
    logger.info(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
    logger.info(f"Average rate: {len(df_final)/total_time:.2f} movies/second")
    logger.info(f"Output saved to: {output_file}")
    logger.info(f"File size: {os.path.getsize(output_file) / (1024*1024):.2f} MB")
    logger.info("="*80)
    
    # Dataset summary
    logger.info("Dataset Summary:")
    logger.info(f"  - Unique genres: {len(set([g for genres in df_final['genres'] for g in eval(genres)]))}")
    logger.info(f"  - Unique directors: {len(set([d for dirs in df_final['director'] for d in eval(dirs)]))}")
    logger.info(f"  - Movies with keywords: {df_final['keywords'].apply(lambda x: len(eval(x)) > 0).sum()}")
    logger.info(f"  - Average cast size: {df_final['cast'].apply(lambda x: len(eval(x))).mean():.1f}")
    logger.info("="*80)
    
    # Clean up checkpoint file
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
        logger.info("Checkpoint file removed")
    
    return True

if __name__ == "__main__":
    # Build movie database
    build_movie_database(resume_from=0)