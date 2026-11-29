"""Configuration centralisée des déploiements Prefect."""

from pathlib import Path

from prefect import serve

from pipeline_prefect import (
    all_flow,
    train_flow,
    evaluate_flow,
    code_flow,
    predict_flow,
    install_flow,
    clean_flow,
)

# Répertoire du projet
PROJECT_DIR = Path(__file__).resolve().parent

# Work pool utilisé
WORK_POOL = "ml-pool"

# Configuration des sept déploiements
DEPLOYMENTS = [
    {
        "flow": all_flow,
        "name": "complete-ml",
        "tags": ["machine-learning", "complete"],
        "description": "Pipeline ML complet",
    },
    {
        "flow": train_flow,
        "name": "training",
        "tags": ["machine-learning", "training"],
        "description": "Entraînement du modèle",
    },
    {
        "flow": evaluate_flow,
        "name": "evaluation",
        "tags": ["machine-learning", "evaluation"],
        "description": "Évaluation du modèle",
    },
    {
        "flow": code_flow,
        "name": "code-quality",
        "tags": ["quality", "testing"],
        "description": "Pipeline de contrôle qualité",
    },
    {
        "flow": predict_flow,
        "name": "predict",
        "tags": ["machine-learning", "prediction"],
        "description": "Prédiction avec le modèle entraîné",
    },
    {
        "flow": install_flow,
        "name": "install",
        "tags": ["maintenance", "dependencies"],
        "description": "Installation des dépendances",
    },
    {
        "flow": clean_flow,
        "name": "clean",
        "tags": ["maintenance", "cleanup"],
        "description": "Nettoyage des fichiers temporaires",
    },
]


def create_deployments():
    """Crée et enregistre les sept déploiements Prefect."""

    deployment_configs = []

    for config in DEPLOYMENTS:
        flow = config["flow"]

        deployment = flow.to_deployment(
    name=config["name"],
    description=config["description"],
    tags=config["tags"],
    work_pool_name=WORK_POOL,
    work_queue_name="default",
)

        deployment_configs.append(deployment)

    print(f"{len(deployment_configs)} deployments configured.")

    return deployment_configs

@task(name="Git Synchronization")
def git_sync_task():
    """Synchronise le projet avec le dépôt Git distant."""
    result = subprocess.run(
        ["git", "pull", "--ff-only", "origin", "main"],
        check=True,
        capture_output=True,
        text=True,
    )
    print(result.stdout)

if __name__ == "__main__":
    print("Starting Prefect deployment configuration...")
    created_deployments = create_deployments()
    print(f"Project directory: {PROJECT_DIR}")
    print(f"Work pool: {WORK_POOL}")
    serve(*created_deployments)
