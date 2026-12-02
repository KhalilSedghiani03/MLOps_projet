"""Orchestration du pipeline Machine Learning avec Prefect."""

import subprocess
import sys
from pathlib import Path
import argparse
import shutil

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    load_scaler,
    predict_model,
)

# ==========================================
# TASK: GIT SYNCHRONIZATION
# ==========================================


@task(name="Git Synchronization")
def git_sync_task():
    """Synchronise le projet avec le dépôt GitHub."""

    project_dir = Path(__file__).resolve().parent

    result = subprocess.run(
        ["git", "pull", "--ff-only", "origin", "main"],
        cwd=project_dir,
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

    project_dir = Path(__file__).resolve().parent
    requirements_file = project_dir / "requirements.txt"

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

    project_dir = Path(__file__).resolve().parent

    print("Starting FastAPI server...")

    process = subprocess.Popen(  # pylint: disable=consider-using-with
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
        cwd=project_dir,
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
    """Formate les fichiers Python du projet avec Black."""

    project_dir = Path(__file__).resolve().parent

    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
    ]

    subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            *files,
        ],
        cwd=project_dir,
        check=True,
    )

    print("Code formatted successfully.")


# ==========================================
# TASK: QUALITY CHECK
# ==========================================


@task(name="Quality Check")
def quality_check_task():
    """Analyse la qualité du code avec Pylint."""

    project_dir = Path(__file__).resolve().parent

    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
    ]

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pylint",
            *files,
        ],
        cwd=project_dir,
        check=True,
    )

    print("Code quality check completed successfully.")


# ==========================================
# TASK: SECURITY CHECK
# ==========================================


@task(name="Security Check")
def security_check_task():
    """Analyse la sécurité du code avec Bandit."""

    project_dir = Path(__file__).resolve().parent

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
        cwd=project_dir,
        check=True,
    )

    print("Security check completed successfully.")


# ==========================================
# TASK: RUN UNIT TESTS
# ==========================================


@task(name="Run Unit Tests")
def run_tests_task():
    """Exécute les tests unitaires avec Pytest."""

    project_dir = Path(__file__).resolve().parent

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "-v",
        ],
        cwd=project_dir,
        check=True,
    )

    print("All unit tests passed successfully.")


# ==========================================
# FLOW: CODE QUALITY
# ==========================================


@flow(name="Code Quality Pipeline")
def code_flow():
    """Exécute les étapes de contrôle et de qualité du code."""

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
def train_model_task(data):
    """Entraîne le modèle à partir des données préparées."""

    x_train, _, y_train, _, _ = data
    model = train_model(x_train, y_train)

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

    predictions = predict_model(model, scaler, new_data)

    print(f"Predictions completed: {len(predictions)} observations.")

    return predictions


# ==========================================
# TASK: EVALUATE MODEL
# ==========================================


@task(name="Evaluate Model")
def evaluate_model_task(model, data):
    """Évalue le modèle sur les données de test."""

    _, x_test, _, y_test, _ = data
    accuracy = evaluate_model(model, x_test, y_test)

    print("Model evaluated successfully.")

    return accuracy


# ==========================================
# FLOW 1: COMPLETE PIPELINE
# ==========================================


@flow(name="Complete ML Pipeline")
def all_flow():
    """Exécute la synchronisation Git, le contrôle qualité et le pipeline ML."""

    # Step 1: Synchronisation GitHub
    git_sync_task()

    # Step 2: Contrôle qualité
    code_flow()

    # Step 3: Préparation des données
    data = prepare_data_task()

    # Step 4: Entraînement
    model = train_model_task(data)

    # Step 5: Sauvegarde
    save_model_task(model)

    # Step 6: Évaluation
    accuracy = evaluate_model_task(model, data)

    # Step 7: Chargement du scaler
    scaler = load_scaler_task()

    # Step 8: Prédiction
    x_test_raw = data[4]
    predictions = predict_model_task(model, scaler, x_test_raw)

    print(f"Accuracy: {accuracy}")
    print(f"Number of predictions: {len(predictions)}")

    return accuracy


# ==========================================
# FLOW 2: TRAIN
# ==========================================


@flow(name="Model Training")
def train_flow():
    """Exécute la préparation, l'entraînement et la sauvegarde du modèle."""

    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)

    return model


# ==========================================
# FLOW 3: EVALUATE
# ==========================================


@flow(name="Model Evaluation")
def evaluate_flow():
    """Charge un modèle existant et évalue ses performances."""

    data = prepare_data_task()
    model = load_model()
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

    x_test_raw = data[4]
    predictions = predict_model_task(model, scaler, x_test_raw)

    print(f"Prediction flow completed: {len(predictions)} predictions.")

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

    project_dir = Path(__file__).resolve().parent

    folders_to_clean = [
        "__pycache__",
        ".pytest_cache",
        ".ipynb_checkpoints",
    ]

    for folder in folders_to_clean:
        folder_path = project_dir / folder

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

    parser = argparse.ArgumentParser(description="Prefect - Machine Learning Pipeline")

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
