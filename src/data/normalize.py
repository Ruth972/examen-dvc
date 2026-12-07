# -*- coding: utf-8 -*-
import os
import logging
import pandas as pd
from sklearn.preprocessing import StandardScaler


def main():
    logger = logging.getLogger(__name__)
    logger.info("Normalizing X_train and X_test datasets")

    processed_dir = os.path.join("data", "processed_data")

    X_train = pd.read_csv(os.path.join(processed_dir, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(processed_dir, "X_test.csv"))

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns
    )

    X_train_scaled.to_csv(os.path.join(processed_dir, "X_train_scaled.csv"), index=False)
    X_test_scaled.to_csv(os.path.join(processed_dir, "X_test_scaled.csv"), index=False)
    logger.info("Saved X_train_scaled.csv and X_test_scaled.csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()