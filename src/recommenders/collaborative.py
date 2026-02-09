import datetime
import json
import logging
import random
from pathlib import Path

import joblib
import pandas as pd
from surprise import (
    SVD,
    Dataset,
    Reader,
    accuracy,
)
from surprise.model_selection import (
    cross_validate,
    train_test_split,
)

# ── Constants ──────────────────────────────────────────────────────────────────

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
N_ITER: int = 10
CV_FOLDS: int = 3
TUNING_SAMPLE_FRAC: float = 0.02

RATINGS_PATH: str = "data/processed/ratings_cleaned.csv"
MODEL_PATH: str = "data/models/svd_model.pkl"
METRICS_PATH: str = "output/cf_metrics.json"


# ── Private Functions ──────────────────────────────────────────────────────────


def _setup_logging() -> logging.Logger:
    """Configure logging to file and console using CLAUDE.md format."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"collaborative_{timestamp}.log"

    logger = logging.getLogger("collaborative")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s"
        )
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger


def _build_param_distributions() -> dict:
    """Return hyperparameter search space for SVD."""
    return {
        "n_factors": [50, 100, 150],
        "n_epochs": [10, 20, 30],
        "lr_all": [0.002, 0.005, 0.01],
        "reg_all": [0.02, 0.05, 0.1],
    }


# ── Public Functions ───────────────────────────────────────────────────────────


def load_ratings(
    path: str,
) -> pd.DataFrame:
    """Load ratings CSV from disk."""
    df = pd.read_csv(path)
    return df


def create_train_test_split(
    ratings: pd.DataFrame,
    test_size: float = TEST_SIZE,
) -> tuple:
    """Build a Surprise Dataset and split into train/test sets.

    Returns:
        tuple of (trainset, testset)
    """
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(
        ratings[["userId", "movieId", "rating"]],
        reader,
    )
    trainset, testset = train_test_split(
        data,
        test_size=test_size,
        random_state=RANDOM_STATE,
    )
    return trainset, testset, data


def run_hyperparameter_search(
    data: Dataset,
    param_distributions: dict,
    n_iter: int = N_ITER,
    cv_folds: int = CV_FOLDS,
    logger: logging.Logger | None = None,
) -> dict:
    """Run randomized hyperparameter search over SVD params.

    Samples n_iter random combinations from param_distributions,
    evaluates each with cross_validate, and returns best params.
    """
    random.seed(RANDOM_STATE)
    all_results: list[dict] = []
    best_rmse = float("inf")
    best_params: dict = {}

    keys = list(param_distributions.keys())
    all_combos = [
        dict(zip(keys, combo))
        for combo in _cartesian_product([param_distributions[k] for k in keys])
    ]
    sampled = random.sample(all_combos, min(n_iter, len(all_combos)))

    for i, params in enumerate(sampled):
        algo = SVD(
            n_factors=params["n_factors"],
            n_epochs=params["n_epochs"],
            lr_all=params["lr_all"],
            reg_all=params["reg_all"],
            random_state=RANDOM_STATE,
        )
        cv_results = cross_validate(
            algo,
            data,
            measures=["rmse", "mae"],
            cv=cv_folds,
            verbose=False,
        )
        mean_rmse = cv_results["test_rmse"].mean()
        mean_mae = cv_results["test_mae"].mean()

        result_entry = {
            "iteration": i + 1,
            "params": params,
            "mean_rmse": float(mean_rmse),
            "mean_mae": float(mean_mae),
        }
        all_results.append(result_entry)

        if logger:
            logger.info(
                f"Iter {i + 1}/{len(sampled)}: "
                f"RMSE={mean_rmse:.4f}, MAE={mean_mae:.4f}, "
                f"params={json.dumps(params, default=str)}"
            )

        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_params = params.copy()

    return {
        "best_params": best_params,
        "best_rmse": float(best_rmse),
        "all_results": all_results,
    }


def _cartesian_product(
    lists: list[list],
) -> list[tuple]:
    """Compute the cartesian product of a list of lists."""
    if not lists:
        return [()]
    result = [()]
    for pool in lists:
        result = [x + (y,) for x in result for y in pool]
    return result


def train_final_model(
    trainset,
    best_params: dict,
) -> SVD:
    """Train SVD with best hyperparameters on full trainset."""
    algo = SVD(
        n_factors=best_params["n_factors"],
        n_epochs=best_params["n_epochs"],
        lr_all=best_params["lr_all"],
        reg_all=best_params["reg_all"],
        random_state=RANDOM_STATE,
    )
    algo.fit(trainset)
    return algo


def evaluate_model(
    algo: SVD,
    testset: list,
) -> dict:
    """Evaluate trained SVD model on testset, returning RMSE and MAE."""
    predictions = algo.test(testset)
    rmse_val = accuracy.rmse(predictions, verbose=False)
    mae_val = accuracy.mae(predictions, verbose=False)
    return {
        "rmse": float(rmse_val),
        "mae": float(mae_val),
    }


def save_model(
    algo: SVD,
    path: str,
) -> None:
    """Save trained SVD model to disk using joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(algo, out_path)


def save_metrics(
    metrics: dict,
    path: str,
) -> None:
    """Save evaluation metrics to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)


def main() -> None:
    """Orchestrate the full collaborative filtering pipeline."""
    logger = _setup_logging()

    logger.info("=== Collaborative Filtering Pipeline ===")

    # Load data
    logger.info(f"Loading ratings from {RATINGS_PATH}")
    ratings = load_ratings(RATINGS_PATH)
    logger.info(f"Loaded {len(ratings)} ratings")

    # Train/test split
    logger.info("Creating train/test split")
    trainset, testset, data = create_train_test_split(ratings, TEST_SIZE)
    logger.info(
        f"Train size: {trainset.n_ratings}, Test size: {len(testset)}"
    )

    # Hyperparameter search on a small sample for speed
    logger.info(f"Sampling {TUNING_SAMPLE_FRAC:.0%} of ratings for hyperparameter tuning")
    ratings_sample = ratings.sample(frac=TUNING_SAMPLE_FRAC, random_state=RANDOM_STATE)
    reader = Reader(rating_scale=(0.5, 5.0))
    data_sample = Dataset.load_from_df(
        ratings_sample[["userId", "movieId", "rating"]],
        reader,
    )
    logger.info(f"Tuning sample size: {len(ratings_sample)} ratings")

    logger.info("Starting hyperparameter search")
    param_distributions = _build_param_distributions()
    search_results = run_hyperparameter_search(
        data=data_sample,
        param_distributions=param_distributions,
        n_iter=N_ITER,
        cv_folds=CV_FOLDS,
        logger=logger,
    )
    logger.info(
        f"Best params: {json.dumps(search_results['best_params'], indent=2, default=str)}"
    )
    logger.info(f"Best CV RMSE: {search_results['best_rmse']:.4f}")

    # Train final model
    logger.info("Training final model with best params")
    algo = train_final_model(trainset, search_results["best_params"])

    # Evaluate
    logger.info("Evaluating on test set")
    metrics = evaluate_model(algo, testset)
    metrics["best_params"] = search_results["best_params"]
    metrics["best_cv_rmse"] = search_results["best_rmse"]
    logger.info(f"Test RMSE: {metrics['rmse']:.4f}, Test MAE: {metrics['mae']:.4f}")

    # Save outputs
    logger.info(f"Saving model to {MODEL_PATH}")
    save_model(algo, MODEL_PATH)

    logger.info(f"Saving metrics to {METRICS_PATH}")
    save_metrics(metrics, METRICS_PATH)

    logger.info("=== Pipeline complete ===")


if __name__ == "__main__":
    main()
