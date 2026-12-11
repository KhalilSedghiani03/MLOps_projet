"""Module de préparation, entraînement et évaluation du modèle ML."""

import pandas as pd
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder


def prepare_data(data_path="Churn_Modelling.csv"):
    """
    Charge, nettoie et prépare les données pour le modèle ML.

    Returns:
        x_train_scaled, x_test_scaled, y_train, y_test
    """

    # 1. Charger les données
    data = pd.read_csv(data_path)

    # 2. Supprimer les colonnes inutiles
    data = data.drop(["Surname", "Geography"], axis=1)

    # 3. Encoder la variable Gender
    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])

    # 4. Supprimer les valeurs manquantes
    data = data.dropna()

    # 5. Séparer les caractéristiques et la cible
    x = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    # 6. Diviser les données (80% entraînement, 20% test)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )

    # 7. Conserver les données de test brutes pour les prédictions
    x_test_raw = x_test.copy()

    # 8. Normaliser les données
    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # 9. Sauvegarder le scaler
    joblib.dump(scaler, "scaler.joblib")

    # 10. Retourner les données préparées
    return x_train_scaled, x_test_scaled, y_train, y_test, x_test_raw



def train_model(
    x_train,
    y_train,
    n_estimators=100,
    random_state=1,
    max_depth=None,
    min_samples_split=2,
):
    """
    Entraîne un modèle Random Forest avec les hyperparamètres fournis.

    Args:
        x_train: Données d'entraînement normalisées.
        y_train: Variables cibles d'entraînement.
        n_estimators: Nombre d'arbres.
        random_state: Graine aléatoire.
        max_depth: Profondeur maximale des arbres.
        min_samples_split: Nombre minimum d'échantillons pour diviser un nœud.

    Returns:
        model: Modèle Random Forest entraîné.
    """

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
    )

    model.fit(x_train, y_train)

    return model


def evaluate_model(model, x_test, y_test):
    """
    Évalue les performances du modèle avec les données de test.

    Args:
        model: Modèle entraîné.
        x_test: Données de test.
        y_test: Valeurs réelles.

    Returns:
        accuracy: Précision du modèle.
    """

    # Effectuer les prédictions
    y_pred = model.predict(x_test)

    # Calculer l'Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Afficher le résultat
    print(f"Accuracy: {accuracy}")

    # Retourner l'Accuracy
    return accuracy


def save_model(model, model_path="model.joblib"):
    """
    Sauvegarde le modèle entraîné dans un fichier.

    Args:
        model: Modèle entraîné.
        model_path: Chemin du fichier de sauvegarde.
    """

    joblib.dump(model, model_path)

    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """
    Charge un modèle précédemment sauvegardé.

    Args:
        model_path: Chemin du modèle sauvegardé.

    Returns:
        model: Modèle chargé.
    """

    model = joblib.load(model_path)

    print(f"Model loaded from {model_path}")

    return model


def load_scaler(scaler_path="scaler.joblib"):
    """
    Charge le scaler précédemment sauvegardé.

    Args:
        scaler_path: Chemin du scaler.

    Returns:
        scaler: Scaler chargé.
    """

    scaler = joblib.load(scaler_path)

    print(f"Scaler loaded from {scaler_path}")

    return scaler


def predict_model(model, scaler, new_data):
    """
    Effectue des prédictions sur de nouvelles données.

    Les données sont vérifiées puis normalisées avec le scaler
    utilisé pendant l'entraînement.
    """
    data = np.asarray(new_data)

    if data.size == 0:
        raise ValueError("Les données de prédiction sont vides.")

    if data.ndim != 2:
        raise ValueError("Les données doivent être un tableau 2D.")

    if data.shape[1] != scaler.n_features_in_:
        raise ValueError(
            f"Nombre de features incorrect : "
            f"{scaler.n_features_in_} attendues, "
            f"{data.shape[1]} reçues."
        )

    try:
        data = data.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Les données doivent être numériques.") from exc

    if not np.isfinite(data).all():
        raise ValueError("Les données contiennent des valeurs invalides.")

    scaled_data = scaler.transform(data)
    predictions = model.predict(scaled_data)

    return predictions
