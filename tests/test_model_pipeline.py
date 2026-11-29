"""Tests unitaires du pipeline Machine Learning."""

import numpy as np

from sklearn.preprocessing import StandardScaler

from model_pipeline import (
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict_model,
)

def test_train_model():
    """Vérifie que le modèle est correctement entraîné."""

    x_train = np.array(
        [[25, 50000], [35, 60000], [45, 70000], [20, 30000], [50, 90000], [30, 45000]]
    )

    y_train = np.array([0, 0, 1, 0, 1, 0])

    model = train_model(x_train, y_train)

    assert model is not None
    assert hasattr(model, "predict")


def test_evaluate_model():
    """Vérifie que l'évaluation retourne une accuracy valide."""

    x_train = np.array(
        [[25, 50000], [35, 60000], [45, 70000], [20, 30000], [50, 90000], [30, 45000]]
    )

    y_train = np.array([0, 0, 1, 0, 1, 0])

    model = train_model(x_train, y_train)

    accuracy = evaluate_model(model, x_train, y_train)

    assert 0 <= accuracy <= 1


def test_save_and_load_model(tmp_path):
    """Vérifie la sauvegarde et le chargement du modèle."""

    x_train = np.array(
        [[25, 50000], [35, 60000], [45, 70000], [20, 30000], [50, 90000], [30, 45000]]
    )

    y_train = np.array([0, 0, 1, 0, 1, 0])

    model = train_model(x_train, y_train)

    model_path = tmp_path / "test_model.joblib"

    save_model(model, str(model_path))

    loaded_model = load_model(str(model_path))

    assert loaded_model is not None
    assert hasattr(loaded_model, "predict")


def create_model_and_scaler():
    """Crée un modèle et un scaler avec 9 features."""

    x_train = np.array([
        [600, 0, 30, 3, 50000, 2, 1, 1, 60000],
        [650, 1, 40, 5, 70000, 1, 1, 0, 70000],
        [700, 0, 50, 7, 80000, 2, 0, 1, 80000],
        [550, 1, 25, 2, 30000, 1, 1, 1, 40000],
        [750, 0, 45, 6, 90000, 3, 1, 0, 90000],
        [620, 1, 35, 4, 45000, 2, 0, 1, 50000],
    ])

    y_train = np.array([0, 0, 1, 0, 1, 0])

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)

    model = train_model(x_scaled, y_train)

    return model, scaler


def test_predict_model():
    """Vérifie que la prédiction retourne les résultats attendus."""

    model, scaler = create_model_and_scaler()

    new_data = np.array([
        [600, 0, 30, 3, 50000, 2, 1, 1, 60000],
        [700, 0, 50, 7, 80000, 2, 0, 1, 80000],
    ])

    predictions = predict_model(model, scaler, new_data)

    assert predictions.shape == (2,)
    assert all(prediction in [0, 1] for prediction in predictions)


def test_predict_model_empty_data():
    """Vérifie le rejet des données vides."""

    model, scaler = create_model_and_scaler()

    try:
        predict_model(model, scaler, [])
        assert False, "Une ValueError était attendue."
    except ValueError:
        pass


def test_predict_model_wrong_features():
    """Vérifie le rejet d'un nombre incorrect de features."""

    model, scaler = create_model_and_scaler()

    new_data = np.zeros((1, 8))

    try:
        predict_model(model, scaler, new_data)
        assert False, "Une ValueError était attendue."
    except ValueError:
        pass


def test_predict_model_non_numeric_data():
    """Vérifie le rejet des données non numériques."""

    model, scaler = create_model_and_scaler()

    new_data = np.array([["invalid"] * 9])

    try:
        predict_model(model, scaler, new_data)
        assert False, "Une ValueError était attendue."
    except ValueError:
        pass


def test_predict_model_nan_data():
    """Vérifie le rejet des valeurs NaN."""

    model, scaler = create_model_and_scaler()

    new_data = np.zeros((1, 9))
    new_data[0, 0] = np.nan

    try:
        predict_model(model, scaler, new_data)
        assert False, "Une ValueError était attendue."
    except ValueError:
        pass


def test_predict_model_infinite_data():
    """Vérifie le rejet des valeurs infinies."""

    model, scaler = create_model_and_scaler()

    new_data = np.zeros((1, 9))
    new_data[0, 0] = np.inf

    try:
        predict_model(model, scaler, new_data)
        assert False, "Une ValueError était attendue."
    except ValueError:
        pass