"""
Interactive demo script for the hybrid movie recommender.

Usage:
    uv run python scripts/demo_recommender.py [user_id]

If no user_id is provided, shows a list of active users to choose from.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd

from src.recommenders.hybrid import (
    _determine_alpha,
    explain_recommendation,
    load_artifacts,
    recommend_for_user,
    recommend_similar_to_movie,
)


def show_user_history(
    user_id: int,
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    n: int = 10,
) -> None:
    """Display a user's top-rated movies."""
    user_ratings = ratings_df[ratings_df["userId"] == user_id].merge(
        movies_df[["movieId", "title", "genres", "year"]], on="movieId"
    )
    top_rated = user_ratings.nlargest(n, "rating")

    print(f"\n{'─' * 60}")
    print(f"TOP {n} RATED MOVIES BY USER {user_id}")
    print(f"{'─' * 60}")

    for _, row in top_rated.iterrows():
        year = f"({int(row['year'])})" if pd.notna(row["year"]) else ""
        genres = row["genres"][:30] if isinstance(row["genres"], str) else ""
        print(f"  ★ {row['rating']:.1f}  {row['title'][:40]:<40} {year:<6} {genres}")


def show_recommendations(
    user_id: int,
    artifacts: dict,
    top_n: int = 10,
    alpha: float | None = None,
) -> pd.DataFrame:
    """Generate and display recommendations for a user."""
    ratings_df = artifacts["ratings_df"]
    actual_alpha = alpha if alpha is not None else _determine_alpha(user_id, ratings_df)

    print(f"\n{'─' * 60}")
    print(f"TOP {top_n} RECOMMENDATIONS (alpha={actual_alpha})")
    print(f"{'─' * 60}")

    recs = recommend_for_user(user_id, artifacts, alpha=alpha, top_n=top_n)

    if recs.empty:
        print("  No recommendations available for this user.")
        return recs

    for i, row in recs.iterrows():
        year = f"({int(row['year'])})" if pd.notna(row.get("year")) else ""
        print(
            f"  {i+1:2}. {row['title'][:42]:<42} {year:<6} "
            f"score={row['hybrid_score']:.3f} "
            f"(CF={row['cf_score']:.2f}, CB={row['cb_score']:.2f})"
        )

    return recs


def show_explanation(
    user_id: int,
    movie_id: int,
    artifacts: dict,
) -> None:
    """Show why a movie was recommended."""
    movies_df = artifacts["movies_df"]
    movie_row = movies_df[movies_df["movieId"] == movie_id]
    title = movie_row.iloc[0]["title"] if not movie_row.empty else f"Movie {movie_id}"

    exp = explain_recommendation(user_id, movie_id, artifacts)

    print(f"\n{'─' * 60}")
    print(f"WHY '{title[:50]}'?")
    print(f"{'─' * 60}")
    print(f"  CF predicted rating: {exp['cf_predicted_rating']:.2f} / 5.0")
    print(f"  CB similarity:       {exp['cb_similarity']:.4f}")
    print(f"  Hybrid score:        {exp['hybrid_score']:.4f}")
    print(f"  Alpha used:          {exp['alpha_used']}")

    if exp["shared_features"]:
        print("\n  Top matching features:")
        for feat in exp["shared_features"][:7]:
            print(f"    • {feat['feature']}: {feat['score']:.4f}")


def show_similar_movies(
    movie_id: int,
    artifacts: dict,
    top_n: int = 5,
) -> None:
    """Show movies similar to a given movie."""
    movies_df = artifacts["movies_df"]
    movie_row = movies_df[movies_df["movieId"] == movie_id]
    title = movie_row.iloc[0]["title"] if not movie_row.empty else f"Movie {movie_id}"

    print(f"\n{'─' * 60}")
    print(f"MOVIES SIMILAR TO '{title[:45]}'")
    print(f"{'─' * 60}")

    similar = recommend_similar_to_movie(movie_id, artifacts, top_n=top_n)

    if similar.empty:
        print("  No similar movies found.")
        return

    for i, row in similar.iterrows():
        year = f"({int(row['year'])})" if pd.notna(row.get("year")) else ""
        print(f"  {i+1}. {row['title'][:45]:<45} {year:<6} sim={row['similarity']:.3f}")


def list_active_users(
    ratings_df: pd.DataFrame,
    min_ratings: int = 50,
    n: int = 20,
) -> list[int]:
    """List users with the most ratings."""
    counts = ratings_df.groupby("userId").size().sort_values(ascending=False)
    active = counts[counts >= min_ratings].head(n)

    print(f"\n{'─' * 60}")
    print(f"ACTIVE USERS (>= {min_ratings} ratings)")
    print(f"{'─' * 60}")

    for uid, count in active.items():
        print(f"  User {uid}: {count:,} ratings")

    return active.index.tolist()


def interactive_menu(
    user_id: int,
    artifacts: dict,
) -> None:
    """Interactive menu for exploring recommendations."""
    ratings_df = artifacts["ratings_df"]
    movies_df = artifacts["movies_df"]
    n_ratings = len(ratings_df[ratings_df["userId"] == user_id])

    print("\n" + "=" * 60)
    print(f"  HYBRID RECOMMENDER DEMO — USER {user_id} ({n_ratings:,} ratings)")
    print("=" * 60)

    recs = None

    while True:
        print("\n  [1] Show user's top-rated movies")
        print("  [2] Get recommendations (adaptive alpha)")
        print("  [3] Get recommendations (custom alpha)")
        print("  [4] Explain a recommendation")
        print("  [5] Find similar movies")
        print("  [6] Switch user")
        print("  [q] Quit")

        choice = input("\n  Enter choice: ").strip().lower()

        if choice == "1":
            show_user_history(user_id, ratings_df, movies_df, n=10)

        elif choice == "2":
            recs = show_recommendations(user_id, artifacts, top_n=10)

        elif choice == "3":
            try:
                alpha = float(input("  Enter alpha (0.0=pure CB, 1.0=pure CF): "))
                alpha = max(0.0, min(1.0, alpha))
                recs = show_recommendations(user_id, artifacts, top_n=10, alpha=alpha)
            except ValueError:
                print("  Invalid alpha value.")

        elif choice == "4":
            if recs is None or recs.empty:
                print("  Run recommendations first (option 2 or 3).")
                continue
            try:
                idx = int(input("  Enter recommendation number (1-10): ")) - 1
                if 0 <= idx < len(recs):
                    movie_id = int(recs.iloc[idx]["movieId"])
                    show_explanation(user_id, movie_id, artifacts)
                else:
                    print("  Invalid number.")
            except ValueError:
                print("  Invalid input.")

        elif choice == "5":
            try:
                mid = int(input("  Enter movie ID: "))
                show_similar_movies(mid, artifacts, top_n=5)
            except ValueError:
                print("  Invalid movie ID.")

        elif choice == "6":
            try:
                new_uid = int(input("  Enter new user ID: "))
                if new_uid in ratings_df["userId"].values:
                    user_id = new_uid
                    n_ratings = len(ratings_df[ratings_df["userId"] == user_id])
                    print(f"\n  Switched to user {user_id} ({n_ratings:,} ratings)")
                    recs = None
                else:
                    print("  User not found.")
            except ValueError:
                print("  Invalid user ID.")

        elif choice == "q":
            print("\n  Goodbye!")
            break

        else:
            print("  Invalid choice.")


def main() -> None:
    """Main entry point."""
    print("Loading artifacts (this may take a minute)...")
    artifacts = load_artifacts()
    print("✓ Artifacts loaded successfully.\n")

    ratings_df = artifacts["ratings_df"]

    if len(sys.argv) > 1:
        try:
            user_id = int(sys.argv[1])
            if user_id not in ratings_df["userId"].values:
                print(f"User {user_id} not found in dataset.")
                sys.exit(1)
        except ValueError:
            print(f"Invalid user ID: {sys.argv[1]}")
            sys.exit(1)
    else:
        active_users = list_active_users(ratings_df, min_ratings=50, n=10)
        try:
            user_id = int(input("\nEnter user ID to explore: "))
        except ValueError:
            user_id = active_users[0]
            print(f"Using default user: {user_id}")

    interactive_menu(user_id, artifacts)


if __name__ == "__main__":
    main()
