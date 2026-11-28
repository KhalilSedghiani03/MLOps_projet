"""Tests unitaires du pipeline Machine Learning."""
import numpy as np

from model_pipeline import train_model, evaluate_model, save_model, load_model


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
