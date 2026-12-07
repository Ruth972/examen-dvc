# -*- coding: utf-8 -*-
import os
import logging
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def main():
    logger = logging.getLogger(__name__)
    logger.info("Training RandomForestRegressor with best parameters")

    processed_dir = os.path.join("data", "processed_data")
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)

    X_train = pd.read_csv(os.path.join(processed_dir, "X_train_scaled.csv"))
    y_train = pd.read_csv(os.path.join(processed_dir, "y_train.csv")).values.ravel()
    best_params = joblib.load(os.path.join(models_dir, "best_params.pkl"))

    model = RandomForestRegressor(**best_params, random_state=42)
    model.fit(X_train, y_train)

    model_path = os.path.join(models_dir, "trained_model.pkl")
    joblib.dump(model, model_path)
    logger.info(f"Trained model saved to {model_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()