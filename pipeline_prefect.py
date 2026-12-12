
"""Orchestration du pipeline Machine Learning avec Prefect."""

import argparse
import getpass
import shutil
import subprocess
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    generate_evaluation_report,
    save_evaluation_artifacts,
    save_model,
    load_model,
    load_scaler,
    predict_model,
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_NAME = "RandomForestClassifier"
REGISTERED_MODEL_NAME = "ChurnPredictionModel"

MLFLOW_TRACKING_URI = "http://localhost:5000"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_registry_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("Churn Prediction")

mlflow_client = MlflowClient()


# ==========================================
# HYPERPARAMETERS
# ==========================================

DEFAULT_PARAMS = {
    "n_estimators": 100,
    "random_state": 1,
    "max_depth": None,
    "min_samples_split": 2,
}


# ==========================================
# GIT HELPER FUNCTIONS
# ==========================================

def get_git_commit():
    """Récupère le hash du commit Git actuel."""

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode == 0:
        return result.stdout.strip()

    return "unknown"


def get_git_author():
    """Récupère le nom de l'auteur configuré dans Git."""

    result = subprocess.run(
        ["git", "config", "user.name"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()

    return getpass.getuser()


# ==========================================
# MLFLOW MODEL REGISTRY
# ==========================================


def compare_and_promote_model():
    """
    Compare le Challenger avec le Champion.
    Promeut le Challenger uniquement si les critères
    de performance sont respectés.
    """

    champion = mlflow_client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    challenger = mlflow_client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "challenger",
    )

    # Éviter de comparer une version avec elle-même.

    if champion.version == challenger.version:
        print("Champion and Challenger point to the same version.")
        print("No comparison required.")
        return False

    # Retrieve metrics from MLflow runs.

    champion_metrics = mlflow_client.get_run(
        champion.run_id
    ).data.metrics

    challenger_metrics = mlflow_client.get_run(
        challenger.run_id
    ).data.metrics

    required_metrics = [
        "accuracy",
        "recall_1",
        "f1-score_1",
    ]

    for metric in required_metrics:
        if metric not in champion_metrics or metric not in challenger_metrics:
            raise ValueError(
                f"Missing metric '{metric}' in Champion or Challenger."
            )

    # Comparison rules.

    results = {
        "accuracy": (
            challenger_metrics["accuracy"]
            >= champion_metrics["accuracy"]
        ),
        "recall_1": (
            challenger_metrics["recall_1"]
            > champion_metrics["recall_1"]
        ),
        "f1-score_1": (
            challenger_metrics["f1-score_1"]
            >= champion_metrics["f1-score_1"]
        ),
    }

    print("\n========== MODEL COMPARISON ==========")

    for metric, passed in results.items():
        print(
            f"{metric}: "
            f"Champion={champion_metrics[metric]:.4f} | "
            f"Challenger={challenger_metrics[metric]:.4f} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # Promotion decision.

    if all(results.values()):

        mlflow_client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias="champion",
            version=challenger.version,
        )

        print("\nCHALLENGER PROMOTED SUCCESSFULLY!")
        print(f"New Champion: version {challenger.version}")

        return True

    print("\nPROMOTION REJECTED.")
    print(f"Champion version {champion.version} is preserved.")

    return False


def register_model(model_info):
    """
    Enregistre le modèle dans MLflow Model Registry
    et lance automatiquement sa comparaison.
    """

    print("\nRegistering model in MLflow Model Registry...")

    registered_model = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    version = registered_model.version

    mlflow_client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="challenger",
        version=version,
    )

    print("\nModel successfully registered.")
    print(f"Registered model: {REGISTERED_MODEL_NAME}")
    print(f"Model version: {version}")
    print("Alias assigned: challenger")

    # Automatic Champion / Challenger comparison.

    compare_and_promote_model()

    return version



# ==========================================
# MLFLOW TRACKING
# ==========================================

def log_mlflow_metadata(model, params, x_test, y_test):
    """
    Enregistre les paramètres, tags, métriques,
    artefacts et modèle dans MLflow.

    Cette fonction doit être appelée à l'intérieur
    d'un run MLflow déjà ouvert.
    """

    # 1. Parameters

    mlflow.log_params(
        {
            "model_type": MODEL_NAME,
            **params,
        }
    )

    # 2. Tags

    mlflow.set_tags(
        {
            "author": get_git_author(),
            "model_name": MODEL_NAME,
            "git_commit": get_git_commit(),
        }
    )

    # 3. Main metric

    accuracy = evaluate_model(model, x_test, y_test)

    mlflow.log_metric("accuracy", accuracy)

    # 4. Detailed evaluation report

    report, _ = generate_evaluation_report(
        model,
        x_test,
        y_test,
    )

    for label in ("0", "1", "macro avg", "weighted avg"):
        if label in report:
            for metric in ("precision", "recall", "f1-score"):
                mlflow.log_metric(
                    f"{metric}_{label.replace(' ', '_')}",
                    report[label][metric],
                )

    # 5. Evaluation artifacts

    artifact_dir = save_evaluation_artifacts(
        model,
        x_test,
        y_test,
        output_dir="evaluation_artifacts",
    )

    mlflow.log_artifacts(
        str(artifact_dir),
        artifact_path="evaluation",
    )

        # 6. Log preprocessing scaler

    scaler_path = Path("scaler.joblib")

    if not scaler_path.is_file():
        raise FileNotFoundError(
            f"Scaler file not found: {scaler_path.resolve()}"
        )

    mlflow.log_artifact(
        str(scaler_path),
        artifact_path="preprocessing",
    )

    # 7. Model signature

    input_example = x_test[:5]

    predictions = model.predict(input_example)

    signature = infer_signature(
        input_example,
        predictions,
    )

    # 8. Log model

    model_info = mlflow.sklearn.log_model(
        model,
        name="random_forest_model",
        signature=signature,
        input_example=input_example,
        skops_trusted_types=[
            "sklearn.tree._tree.Tree"
        ],
    )

    # 9. Register model and assign challenger alias

    version = register_model(model_info)

    print("\nMLflow tracking completed successfully.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Registry version: {version}")

    return accuracy


# ==========================================
# TASK: GIT SYNCHRONIZATION
# ==========================================

@task(name="Git Synchronization")
def git_sync_task():
    """Synchronise le projet avec le dépôt GitHub."""

    result = subprocess.run(
        ["git", "pull", "--ff-only", "origin", "main"],
        cwd=PROJECT_DIR,
        check=True,
        capture_output=True,
        text=True,
    )

    print("Git synchronization completed.")
    print(result.stdout)


# ==========================================
# TASK: INSTALL DEPENDENCIES
# ==========================================

@task(name="Install Dependencies")
def install_dependencies_task():
    """Installe les dépendances du projet."""

    requirements_file = PROJECT_DIR / "requirements.txt"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(requirements_file),
        ],
        check=True,
    )

    print("Dependencies installed successfully.")


# ==========================================
# TASK: START FASTAPI
# ==========================================

@task(name="Start FastAPI")
def api_task():
    """Démarre FastAPI en arrière-plan."""

    print("Starting FastAPI server...")
    # pylint: disable=consider-using-with
    # Popen is intentional: FastAPI must run independently in the background.
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=PROJECT_DIR,
        start_new_session=True,
    )

    print(f"FastAPI process started. PID: {process.pid}")
    print("API documentation: http://127.0.0.1:8000/docs")

    return process.pid


# ==========================================
# TASK: FORMAT CODE
# ==========================================

@task(name="Format Code")
def format_code_task():
    """Formate les fichiers Python avec Black."""

    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
    ]

    subprocess.run(
        [sys.executable, "-m", "black", *files],
        cwd=PROJECT_DIR,
        check=True,
    )

    print("Code formatted successfully.")


# ==========================================
# TASK: QUALITY CHECK
# ==========================================

@task(name="Quality Check")
def quality_check_task():
    """Analyse la qualité du code avec Pylint."""

    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
    ]

    subprocess.run(
        [sys.executable, "-m", "pylint", *files],
        cwd=PROJECT_DIR,
        check=True,
    )

    print("Code quality check completed successfully.")


# ==========================================
# TASK: SECURITY CHECK
# ==========================================

@task(name="Security Check")
def security_check_task():
    """Analyse la sécurité du code avec Bandit."""

    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
    ]

    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-r",
            *files,
            "--severity-level",
            "medium",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )

    print("Security check completed successfully.")


# ==========================================
# TASK: RUN UNIT TESTS
# ==========================================

@task(name="Run Unit Tests")
def run_tests_task():
    """Exécute les tests unitaires avec Pytest."""

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "-v",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )

    print("All unit tests passed successfully.")


# ==========================================
# FLOW: CODE QUALITY
# ==========================================

@flow(name="Code Quality Pipeline")
def code_flow():
    """Exécute les étapes de contrôle qualité."""

    install_dependencies_task()
    format_code_task()
    quality_check_task()
    security_check_task()
    run_tests_task()

    print("Code quality pipeline completed successfully.")


# ==========================================
# TASK: PREPARE DATA
# ==========================================

@task(name="Prepare Data")
def prepare_data_task():
    """Prépare les données nécessaires au modèle ML."""

    return prepare_data()


# ==========================================
# TASK: TRAIN MODEL
# ==========================================

@task(name="Train Model")
def train_model_task(data, params=None):
    """Entraîne le modèle avec les hyperparamètres fournis."""

    x_train, _, y_train, _, _ = data

    if params is None:
        params = DEFAULT_PARAMS.copy()

    model = train_model(
        x_train,
        y_train,
        **params,
    )

    print("Model trained successfully.")

    return model


# ==========================================
# TASK: SAVE MODEL
# ==========================================

@task(name="Save Model")
def save_model_task(model):
    """Sauvegarde le modèle entraîné."""

    save_model(model)

    print("Model saved successfully.")


# ==========================================
# TASK: LOAD MODEL
# ==========================================

@task(name="Load Model")
def load_model_task():
    """Charge un modèle précédemment sauvegardé."""

    model = load_model()

    print("Model loaded successfully.")

    return model


# ==========================================
# TASK: LOAD SCALER
# ==========================================

@task(name="Load Scaler")
def load_scaler_task():
    """Charge le scaler utilisé pendant l'entraînement."""

    scaler = load_scaler()

    print("Scaler loaded successfully.")

    return scaler


# ==========================================
# TASK: PREDICT MODEL
# ==========================================

@task(name="Predict Model")
def predict_model_task(model, scaler, new_data):
    """Effectue des prédictions sur les données brutes."""

    predictions = predict_model(
        model,
        scaler,
        new_data,
    )

    print(
        f"Predictions completed: {len(predictions)} observations."
    )

    return predictions


# ==========================================
# TASK: EVALUATE MODEL
# ==========================================

@task(name="Evaluate Model")
def evaluate_model_task(model, data):
    """Évalue le modèle sur les données de test."""

    _, x_test, _, y_test, _ = data

    accuracy = evaluate_model(
        model,
        x_test,
        y_test,
    )

    print("Model evaluated successfully.")

    return accuracy


# ==========================================
# FLOW 1: COMPLETE PIPELINE
# ==========================================

@flow(name="Complete ML Pipeline")
def all_flow(
    n_estimators=100,
    random_state=1,
    max_depth=None,
    min_samples_split=2,
):
    """Exécute le pipeline complet avec tracking MLflow."""

    git_sync_task()
    code_flow()

    params = {
        "n_estimators": n_estimators,
        "random_state": random_state,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
    }

    with mlflow.start_run(run_name="Complete-ML-Pipeline"):

        data = prepare_data_task()

        model = train_model_task(data, params)

        x_test = data[1]
        y_test = data[3]

        accuracy = log_mlflow_metadata(
            model,
            params,
            x_test,
            y_test,
        )

        save_model_task(model)

        scaler = load_scaler_task()

        predictions = predict_model_task(
            model,
            scaler,
            data[4],
        )

        print(f"Accuracy: {accuracy}")
        print(f"Number of predictions: {len(predictions)}")

    return accuracy


# ==========================================
# FLOW 2: TRAIN
# ==========================================

@flow(name="Model Training")
def train_flow(
    n_estimators=100,
    random_state=1,
    max_depth=None,
    min_samples_split=2,
):
    """Exécute l'entraînement avec tracking et registry MLflow."""

    params = {
        "n_estimators": n_estimators,
        "random_state": random_state,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
    }

    with mlflow.start_run(run_name="Random-Forest-Training"):

        data = prepare_data_task()

        model = train_model_task(data, params)

        accuracy = log_mlflow_metadata(
            model,
            params,
            data[1],
            data[3],
        )

        save_model_task(model)

        print(f"Accuracy enregistrée dans MLflow : {accuracy}")
        print("MLflow tracking and registry completed successfully.")

    return model


# ==========================================
# FLOW 3: EVALUATE
# ==========================================

@flow(name="Model Evaluation")
def evaluate_flow():
    """Charge un modèle existant et évalue ses performances."""

    data = prepare_data_task()
    model = load_model_task()

    accuracy = evaluate_model_task(model, data)

    return accuracy


# ==========================================
# FLOW 4: PREDICTION
# ==========================================

@flow(name="Model Prediction")
def predict_flow():
    """Charge le modèle et effectue des prédictions."""

    data = prepare_data_task()

    model = load_model_task()
    scaler = load_scaler_task()

    predictions = predict_model_task(
        model,
        scaler,
        data[4],
    )

    print(
        f"Prediction flow completed: {len(predictions)} predictions."
    )

    return predictions.tolist()


# ==========================================
# FLOW 5: INSTALL
# ==========================================

@flow(name="Install Dependencies")
def install_flow():
    """Installe les dépendances du projet."""

    install_dependencies_task()

    print("Installation flow completed successfully.")


# ==========================================
# TASK: CLEAN PROJECT
# ==========================================

@task(name="Clean Project")
def clean_project_task():
    """Supprime les fichiers temporaires et les caches."""

    folders_to_clean = [
        "__pycache__",
        ".pytest_cache",
        ".ipynb_checkpoints",
    ]

    for folder in folders_to_clean:
        folder_path = PROJECT_DIR / folder

        if folder_path.exists():
            shutil.rmtree(folder_path)
            print(f"Deleted: {folder}")

    print("Project cleaned successfully.")


# ==========================================
# FLOW 6: CLEAN
# ==========================================

@flow(name="Project Cleanup")
def clean_flow():
    """Nettoie les fichiers temporaires du projet."""

    clean_project_task()

    print("Cleanup flow completed successfully.")


# ==========================================
# FLOW 7: API
# ==========================================

@flow(name="FastAPI Service")
def api_flow():
    """Démarre le service REST FastAPI."""

    api_task()


# ==========================================
# MAIN: SELECT FLOW
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Prefect - Machine Learning Pipeline"
    )

    parser.add_argument(
        "--flow",
        type=str,
        choices=[
            "all",
            "train",
            "evaluate",
            "code",
            "predict",
            "install",
            "clean",
            "api",
        ],
        required=True,
        help="Select the flow to execute",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "train":
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()

    elif args.flow == "predict":
        predict_flow()

    elif args.flow == "install":
        install_flow()

    elif args.flow == "clean":
        clean_flow()

    elif args.flow == "api":
        api_flow()
