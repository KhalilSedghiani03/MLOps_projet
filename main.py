"""Point d'entrée CLI pour le pipeline de Machine Learning."""

import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    """Exécute les étapes du pipeline selon les arguments CLI."""

    # Create the argument parser
    parser = argparse.ArgumentParser(
        description="Machine Learning Pipeline - Customer Churn"
    )

    # Define CLI arguments
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--save", action="store_true", help="Save the model")
    parser.add_argument("--load", action="store_true", help="Load the model")

    # Parse arguments
    args = parser.parse_args()

    # Prepare data
    if args.prepare:
        prepare_data()
        print("Data prepared.")

    # Train model
    if args.train:
        x_train, _, y_train, _, _ = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    # Evaluate model
    if args.evaluate:
        _, x_test, _, y_test, _ = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    # Save model
    if args.save:
        x_train, _, y_train, _, _ = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)

    # Load model
    if args.load:
        load_model()


if __name__ == "__main__":
    main()
