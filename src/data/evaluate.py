# -*- coding: utf-8 -*-
import os
import json
import logging
import joblib
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


def main():
    logger = logging.getLogger(__name__)
    logger.info("Evaluating trained model")

    processed_dir = os.path.join("data", "processed_data")
    models_dir = "models"
    metrics_dir = "metrics"
    os.makedirs(metrics_dir, exist_ok=True)

    X_test = pd.read_csv(os.path.join(processed_dir, "X_test_scaled.csv"))
    y_test = pd.read_csv(os.path.join(processed_dir, "y_test.csv")).values.ravel()
    model = joblib.load(os.path.join(models_dir, "trained_model.pkl"))

    y_pred = model.predict(X_test)

    # 1. Sauvegarde des prédictions dans data/predictions.csv
    predictions_df = pd.DataFrame({
        "y_true": y_test,
        "y_pred": y_pred,
    })
    predictions_path = os.path.join("data", "predictions.csv")
    predictions_df.to_csv(predictions_path, index=False)

    # 2. Sauvegarde des métriques dans metrics/scores.json
    scores = {
        "mse": float(mean_squared_error(y_test, y_pred)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
    }
    scores_path = os.path.join(metrics_dir, "scores.json")
    with open(scores_path, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=4)

    logger.info(f"Saved predictions to {predictions_path} and scores to {scores_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()