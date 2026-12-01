
"""Configuration centralisée des déploiements Prefect depuis GitHub."""

from prefect import flow
from prefect.runner.storage import GitRepository

# Configuration générale
REPO_URL = "https://github.com/KhalilSedghiani03/MLOps_projet.git"
BRANCH = "main"
WORK_POOL = "ml-pool"
WORK_QUEUE = "default"

# Configuration des sept déploiements
DEPLOYMENTS = [
    {
        "flow_name": "all_flow",
        "name": "complete-ml",
        "tags": ["machine-learning", "complete"],
        "description": "Pipeline ML complet",
    },
    {
        "flow_name": "train_flow",
        "name": "training",
        "tags": ["machine-learning", "training"],
        "description": "Entraînement du modèle",
    },
    {
        "flow_name": "evaluate_flow",
        "name": "evaluation",
        "tags": ["machine-learning", "evaluation"],
        "description": "Évaluation du modèle",
    },
    {
        "flow_name": "code_flow",
        "name": "code-quality",
        "tags": ["quality", "testing"],
        "description": "Pipeline de contrôle qualité",
    },
    {
        "flow_name": "predict_flow",
        "name": "predict",
        "tags": ["machine-learning", "prediction"],
        "description": "Prédiction avec le modèle entraîné",
    },
    {
        "flow_name": "install_flow",
        "name": "install",
        "tags": ["maintenance", "dependencies"],
        "description": "Installation des dépendances",
    },
    {
        "flow_name": "clean_flow",
        "name": "clean",
        "tags": ["maintenance", "cleanup"],
        "description": "Nettoyage des fichiers temporaires",
    },
]


def create_deployments():
    """Charge les flows depuis GitHub et crée les déploiements."""

    deployment_ids = []

    for config in DEPLOYMENTS:
        print(f"\nDeploying: {config['name']}")

        storage = GitRepository(
            url=REPO_URL,
            branch=BRANCH,
            pull_interval=60,
        )

        remote_flow = flow.from_source(
            source=storage,
            entrypoint=f"pipeline_prefect.py:{config['flow_name']}",
        )

        deployment_id = remote_flow.deploy(
            name=config["name"],
            work_pool_name=WORK_POOL,
            work_queue_name=WORK_QUEUE,
            description=config["description"],
            tags=config["tags"],
            build=False,
            print_next_steps=False,
        )

        deployment_ids.append(deployment_id)

        print(f"Deployment created: {config['name']}")
        print(f"ID: {deployment_id}")

    return deployment_ids


if __name__ == "__main__":
    print("Starting GitHub deployment configuration...")
    print(f"Repository: {REPO_URL}")
    print(f"Branch: {BRANCH}")
    print(f"Work Pool: {WORK_POOL}")

    created_deployments = create_deployments()

    print(
        f"\nSuccessfully configured "
        f"{len(created_deployments)} deployments."
    )
