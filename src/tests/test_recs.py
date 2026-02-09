import pandas as pd

from src.recommenders.hybrid import load_artifacts, recommend_for_user, explain_recommendation

def pick_active_users(ratings_df: pd.DataFrame, min_ratings: int = 20, n: int = 5):
    counts = ratings_df.groupby("userId").size().sort_values(ascending=False)
    return counts[counts >= min_ratings].head(n).index.tolist()

def main():
    artifacts = load_artifacts()
    ratings_df = artifacts["ratings_df"]

    # pick a user with plenty of history
    user_ids = pick_active_users(ratings_df, min_ratings=50, n=3)
    print("Testing users:", user_ids)

    for uid in user_ids:
        print("\n" + "=" * 80)
        print(f"USER {uid} (adaptive alpha)")
        recs = recommend_for_user(uid, artifacts, alpha=None, top_n=10)

        if recs.empty:
            print("No recs returned.")
            continue

        print(recs[["movieId", "title", "hybrid_score", "cf_score", "cb_score"]].to_string(index=False))

        # explain the top recommendation
        top_mid = int(recs.iloc[0]["movieId"])
        exp = explain_recommendation(uid, top_mid, artifacts)
        print("\nExplanation for top rec:")
        print(exp)

if __name__ == "__main__":
    main()
