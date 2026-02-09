import pandas as pd
import numpy as np
import os
import ast
import logging
from pathlib import Path

import datetime

# Configure logging
def setup_logging():
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"preprocessor_{timestamp}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

class MovieDataPreprocessor:
    """
    Production-grade preprocessor for MovieLens and TMDb data.
    Implements cleaning steps identified in exploratory analysis.
    """
    
    def __init__(self, raw_data_dir="data/raw", processed_data_dir="data/processed"):
        self.raw_data_dir = Path(raw_data_dir)
        self.processed_data_dir = Path(processed_data_dir)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        
        # Define file paths
        self.movies_input_path = self.raw_data_dir / "movies_metadata.csv" # Adjusted based on actual location
        self.ratings_input_path = self.raw_data_dir / "ml-32m/ratings.csv"
        
        self.movies_output_path = self.processed_data_dir / "movies_metadata_cleaned.csv"
        self.ratings_output_path = self.processed_data_dir / "ratings_cleaned.csv"

    def fix_line_terminators(self, file_path):
        """
        Fix unusual line terminators (U+2028 and U+2029) that can break CSV parsing.
        Reads file as text, replaces terminators, and writes back.

        Args:
            file_path (str or Path): Path to the file to check and fix.

        Returns:
            None
        """
        logger.info(f"Checking line terminators in {file_path}...")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            count_2028 = content.count('\u2028')
            count_2029 = content.count('\u2029')
            
            if count_2028 > 0 or count_2029 > 0:
                logger.info(f"Found {count_2028} U+2028 and {count_2029} U+2029 terminators. Fixing...")
                content = content.replace('\u2028', '\n').replace('\u2029', '\n')
                
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                logger.info("Line terminators fixed.")
            else:
                logger.info("No unusual line terminators found.")
                
        except Exception as e:
            logger.error(f"Error fixing line terminators: {e}")
            raise

    def parse_list_column(self, val):
        """
        Safely parse string representation of lists.

        Args:
            val (str or any): The value to parse. Typically a string like "['Action', 'Comedy']".

        Returns:
            list: The parsed list. Returns an empty list if parsing fails or input is null/empty.
        """
        if pd.isna(val) or val == "":
            return []
        if isinstance(val, list):
            return val
        try:
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            return []

    def clean_movies(self) -> pd.DataFrame:
        """
        Load and clean movies metadata.
        
        Cleaning Steps:
        1. Fix line terminators in raw file
        2. Load CSV data
        3. Drop rows where 'year' is missing
        4. Filter for movies released in year 2000 or later
        5. Deduplicate entries based on 'tmdbId'
        6. Convert 'tmdbId' and 'year' to integers, 'title' to string
        7. Parse stringified list columns (genres, director, cast, keywords)
        8. Fill missing 'overview' values with empty strings

        Args:
            None

        Returns:
            pd.DataFrame: The cleaned movies dataframe ready for processing.
        """
        logger.info("Starting movie cleaning pipeline...")
        
        # 1. Fix line terminators
        if self.movies_input_path.exists():
            self.fix_line_terminators(self.movies_input_path)
        else:
            logger.error(f"Movies file not found at {self.movies_input_path}")
            raise FileNotFoundError(f"Movies file not found at {self.movies_input_path}")

        # 2. Load CSV
        df = pd.read_csv(self.movies_input_path)
        initial_count = len(df)
        logger.info(f"Loaded {initial_count} movies.")

        # 3. Drop rows with missing year
        missing_years = df['year'].isna().sum()
        df = df.dropna(subset=['year'])
        if missing_years > 0:
            logger.info(f"Dropped {missing_years} movies with missing year.")

        # 4. Restrict to years >= 2000
        # Ensure year is numeric first to handle potential parsing issues, though loader sets it as float
        df['year'] = pd.to_numeric(df['year'], errors='coerce')
        df = df.dropna(subset=['year']) # Drop check again after coercion
        
        old_movies_mask = df['year'] < 2000
        old_movies_count = old_movies_mask.sum()
        df = df[~old_movies_mask].copy()
        if old_movies_count > 0:
            logger.info(f"Filtered {old_movies_count} movies released before 2000.")

        # 5. Remove duplicate tmdbIds
        dup_count = df['tmdbId'].duplicated().sum()
        df = df.drop_duplicates(subset='tmdbId', keep='first')
        if dup_count > 0:
            logger.info(f"Removed {dup_count} duplicate tmdbIds.")

        # 6. Convert data types
        try:
            df['tmdbId'] = df['tmdbId'].astype('int64')
            df['year'] = df['year'].astype('int64')
            df['title'] = df['title'].astype(str)
            logger.info("Converted tmdbId and year to integers.")
        except Exception as e:
            logger.error(f"Error converting data types: {e}")
            raise

        # 7. Parse list-like columns
        list_cols = ['genres', 'director', 'cast', 'keywords']
        for col in list_cols:
            if col in df.columns:
                # Fill NaNs with empty list string representation before parsing if needed, 
                # but parse_list_column handles NaNs gracefully.
                # However, ast.literal_eval needs string.
                df[col] = df[col].apply(self.parse_list_column)
                logger.info(f"Parsed column: {col}")

        # 8. Fill missing overview
        missing_overview = df['overview'].isna().sum()
        df['overview'] = df['overview'].fillna('')
        if missing_overview > 0:
            logger.info(f"Filled {missing_overview} missing overviews with empty strings.")

        # Verification
        self.verify_movies(df)

        logger.info(f"Movie cleaning complete. Final count: {len(df)}")
        return df

    def verify_movies(self, df):
        """
        Perform post-cleaning verification on movies data.
        
        Args:
            df (pd.DataFrame): The cleaned movies dataframe.
            
        Returns:
            None
        """
        logger.info("--- Verifying Movies Data ---")
        
        # Check for missing values
        null_counts = df.isnull().sum()
        total_nulls = null_counts.sum()
        if total_nulls == 0:
            logger.info("CHECK PASSED: 0 missing values in all columns.")
        else:
            logger.warning(f"CHECK FAILED: Found missing values:\n{null_counts[null_counts > 0]}")

        # Check for duplicates
        dupes = df['tmdbId'].duplicated().sum()
        if dupes == 0:
            logger.info("CHECK PASSED: 0 duplicate tmdbIds.")
        else:
            logger.warning(f"CHECK FAILED: Found {dupes} duplicate tmdbIds.")
            
        # Check year range (Outliers)
        outliers = df[df['year'] < 2000]
        if len(outliers) == 0:
             logger.info("CHECK PASSED: 0 movies before year 2000 (Outliers).")
        else:
             logger.warning(f"CHECK FAILED: Found {len(outliers)} movies before year 2000.")

        logger.info("-----------------------------")

    def clean_ratings(self, valid_movie_ids: set) -> pd.DataFrame:
        """
        Load and clean ratings data.
        
        Processing Steps:
        1. Load ratings CSV (optimizing memory by selecting only necessary columns if possible)
        2. Filter ratings to include only those associated with the cleaned movies (valid_movie_ids)

        Args:
            valid_movie_ids (set): A set of movieIds (integers) that exist in the cleaned movies dataset.

        Returns:
            pd.DataFrame: The filtered and cleaned ratings dataframe.
        """
        logger.info("Starting ratings cleaning pipeline...")
        
        if not self.ratings_input_path.exists():
             logger.error(f"Ratings file not found at {self.ratings_input_path}")
             raise FileNotFoundError(f"Ratings file not found at {self.ratings_input_path}")

        # Loading chunks might be better for 32M ratings, but notebook loaded all. 
        # Notebook says "Ratings before: 32,000,204". 
        # Will restrict columns to save memory if possible, but load all for filtering.
        logger.info(f"Loading ratings from {self.ratings_input_path}...")
        
        # Use iterator or chunks if memory is an issue, but for now assuming it fits like in notebook
        # Just loading relevant columns
        try:
            df = pd.read_csv(self.ratings_input_path, usecols=['userId', 'movieId', 'rating', 'timestamp'])
        except ValueError:
             # Fallback if columns differ
             df = pd.read_csv(self.ratings_input_path)
        
        initial_count = len(df)
        logger.info(f"Loaded {initial_count} ratings.")

        # Filter by valid movie IDs
        logger.info("Filtering ratings by valid movies...")
        df = df[df['movieId'].isin(valid_movie_ids)].copy()
        final_count = len(df)
        logger.info(f"Ratings filtered. Kept {final_count} ratings (Removed {initial_count - final_count}).")

        # Verification
        self.verify_ratings(df)

        return df

    def filter_sparse_data(self, df: pd.DataFrame, min_user_ratings: int = 5, min_movie_ratings: int = 10) -> pd.DataFrame:
        """
        Filter out users and movies with too few ratings to reduce sparsity.
        
        Args:
            df (pd.DataFrame): Ratings dataframe.
            min_user_ratings (int): Minimum ratings a user must have to be kept.
            min_movie_ratings (int): Minimum ratings a movie must have to be kept.
            
        Returns:
            pd.DataFrame: Filtered ratings dataframe.
        """
        logger.info(f"Filtering sparse data (Min user ratings: {min_user_ratings}, Min movie ratings: {min_movie_ratings})...")
        original_count = len(df)
        
        # Iterative filtering (filtering one might affect the other, usually doing it once is enough for first pass, 
        # or iteratively until convergence. Simple approach: filter users, then movies.)
        
        # 1. Filter Users
        user_counts = df['userId'].value_counts()
        active_users = user_counts[user_counts >= min_user_ratings].index
        df = df[df['userId'].isin(active_users)].copy()
        logger.info(f"Filtered users. kept {len(active_users)}/{len(user_counts)} users. Ratings: {len(df)}")
        
        # 2. Filter Movies
        movie_counts = df['movieId'].value_counts()
        active_movies = movie_counts[movie_counts >= min_movie_ratings].index
        df = df[df['movieId'].isin(active_movies)].copy()
        logger.info(f"Filtered movies. kept {len(active_movies)}/{len(movie_counts)} movies. Ratings: {len(df)}")
        
        logger.info(f"Sparsity filter complete. Removed {original_count - len(df)} ratings.")
        return df

    def verify_ratings(self, df):
        """
        Perform post-cleaning verification on ratings data.
        
        Args:
            df (pd.DataFrame): The cleaned ratings dataframe.
            
        Returns:
            None
        """
        logger.info("--- Verifying Ratings Data ---")
        
        # Check for missing values
        null_counts = df.isnull().sum()
        total_nulls = null_counts.sum()
        if total_nulls == 0:
            logger.info("CHECK PASSED: 0 missing values in ratings.")
        else:
            logger.warning(f"CHECK FAILED: Found missing values in ratings:\n{null_counts[null_counts > 0]}")
            
        # Check value range
        invalid_ratings = df[(df['rating'] < 0) | (df['rating'] > 5)]
        if len(invalid_ratings) == 0:
            logger.info("CHECK PASSED: 0 ratings outside 0-5 range.")
        else:
             logger.warning(f"CHECK FAILED: Found {len(invalid_ratings)} invalid ratings.")

        logger.info("------------------------------")

    def run(self):
        """
        Run the full preprocessing pipeline.
        
        Sequentially executes:
        1. Movie cleaning
        2. Saving cleaned movies
        3. Rating cleaning (dependent on cleaned movies)
        4. Saving cleaned ratings

        Args:
            None

        Returns:
            None
        """
        
        # 1. Clean Movies
        movies_df = self.clean_movies()
        
        # Save cleaned movies
        logger.info(f"Saving cleaned movies to {self.movies_output_path}...")
        movies_df.to_csv(self.movies_output_path, index=False)
        
        # 2. Clean Ratings
        # valid_movie_ids from the cleaned movies dataframe
        valid_movie_ids = set(movies_df['movieId'].unique())
        
        ratings_df = self.clean_ratings(valid_movie_ids)
        
        # 3. Filter Sparse Data
        ratings_df = self.filter_sparse_data(ratings_df, min_user_ratings=5, min_movie_ratings=10)
        
        # Save cleaned ratings
        logger.info(f"Saving cleaned ratings to {self.ratings_output_path}...")
        ratings_df.to_csv(self.ratings_output_path, index=False)
        
        logger.info("Preprocessing pipeline completed successfully.")

if __name__ == "__main__":
    # Ensure directories exist relative to where script is run, or absolute
    # Assuming script is run from project root
    processor = MovieDataPreprocessor()
    processor.run()
