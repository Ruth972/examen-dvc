# -*- coding: utf-8 -*-
import os
import logging
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV


def main():
    logger = logging.getLogger(__name__)
    logger.info("Running GridSearchCV for RandomForestRegressor")

    processed_dir = os.path.join("data", "processed_data")
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)

    X_train = pd.read_csv(os.path.join(processed_dir, "X_train_scaled.csv"))
    y_train = pd.read_csv(os.path.join(processed_dir, "y_train.csv")).values.ravel()

    model = RandomForestRegressor(random_state=42)
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
    }

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_params_path = os.path.join(models_dir, "best_params.pkl")
    joblib.dump(grid_search.best_params_, best_params_path)
    logger.info(f"Best parameters saved to {best_params_path}: {grid_search.best_params_}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()