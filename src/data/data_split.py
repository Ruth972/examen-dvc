# -*- coding: utf-8 -*-
import os
import logging
import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    """Splits raw dataset into X_train, X_test, y_train, y_test
    and saves them in data/processed_data.
    """
    logger = logging.getLogger(__name__)
    logger.info("Splitting raw dataset into train and test sets")

    input_filepath = os.path.join("data", "raw_data", "raw.csv")
    output_folderpath = os.path.join("data", "processed_data")

    # 1. Chargement du dataset
    df = pd.read_csv(input_filepath)

    # 2. Suppression des colonnes non numériques (ex: 'date')
    df = df.select_dtypes(include=["number"])

    # 3. Séparation features / cible (silica_concentrate est la dernière colonne)
    target_col = "silica_concentrate"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 4. Découpage train / test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 5. Création du dossier de sortie si inexistant
    os.makedirs(output_folderpath, exist_ok=True)

    # 6. Sauvegarde des 4 fichiers CSV
    datasets = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }

    for name, data in datasets.items():
        output_path = os.path.join(output_folderpath, f"{name}.csv")
        data.to_csv(output_path, index=False)
        logger.info(f"Saved {output_path}")


if __name__ == "__main__":
    log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    main()