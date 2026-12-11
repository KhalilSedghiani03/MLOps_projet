
"""Point d'entrée CLI pour le pipeline de Machine Learning."""

import argparse
import mlflow
import mlflow.sklearn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    load_scaler,
)


# Configuration MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Churn Prediction")


def train_with_mlflow():
    """Entraîne le modèle et enregistre les résultats dans MLflow."""

    x_train, x_test, y_train, y_test, _ = prepare_data()

    with mlflow.start_run(run_name="RandomForest-Churn"):

        # Entraînement
        model = train_model(x_train, y_train)

        # Paramètres
        mlflow.log_params({
            "model_type": "RandomForestClassifier",
            "n_estimators": 100,
            "random_state": 1,
            "test_size": 0.2,
        })

        # Évaluation
        y_pred = model.predict(x_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(
                y_test, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_test, y_pred, zero_division=0
            ),
            "f1_score": f1_score(
                y_test, y_pred, zero_division=0
            ),
        }

        mlflow.log_metrics(metrics)

        # Enregistrement du modèle et du scaler

        mlflow.sklearn.log_model(
            model,
            name="random_forest_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )


        mlflow.log_artifact("scaler.joblib")

        # Sauvegarde locale
        save_model(model)

        print("\n===== METRIQUES MLflow =====")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nModèle enregistré dans MLflow.")


def main():
    """Exécute les étapes du pipeline selon les arguments CLI."""

    parser = argparse.ArgumentParser(
        description="Machine Learning Pipeline - Customer Churn"
    )

    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--save", action="store_true", help="Save the model")
    parser.add_argument("--load", action="store_true", help="Load the model")

    args = parser.parse_args()

    if args.prepare:
        prepare_data()
        print("Data prepared.")

    if args.train:
        train_with_mlflow()
        print("Model trained and saved.")

    if args.evaluate:
        _, x_test, _, y_test, _ = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    if args.save:
        train_with_mlflow()

    if args.load:
        load_model()


if __name__ == "__main__":
    main()
