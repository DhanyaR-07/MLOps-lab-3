import os
import sys
import yaml
import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import load_data, split_data
from evaluate import evaluate_model

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(config_path=None):
    if config_path is None:
        config_path = os.path.join(BASE_DIR, "configs", "config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main():
    # 1. Load configuration
    config = load_config()

    # Set experiment name
    mlflow.set_experiment("breast_cancer_classification")

    with mlflow.start_run():

        # 2. Load dataset
        df = load_data()

        # 3. Split data
        X_train, X_test, y_train, y_test = split_data(
            df,
            test_size=config["training"]["test_size"],
            random_state=config["training"]["random_state"]
        )

        # 4. Log parameters
        mlflow.log_param("model_type", config["model"]["type"])
        mlflow.log_param("n_estimators", config["model"]["n_estimators"])
        mlflow.log_param("max_depth", config["model"]["max_depth"])
        mlflow.log_param("test_size", config["training"]["test_size"])
        mlflow.log_param("random_state", config["training"]["random_state"])

        # 5. Train model
        model = RandomForestClassifier(
            n_estimators=config["model"]["n_estimators"],
            max_depth=config["model"]["max_depth"],
            min_samples_split=config["model"]["min_samples_split"],
            random_state=config["training"]["random_state"]
        )
        model.fit(X_train, y_train)

        # 6. Evaluate model
        metrics = evaluate_model(model, X_test, y_test, base_dir=BASE_DIR)
        print("Evaluation Metrics:", metrics)

        # 7. Log metrics
        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("precision", metrics["precision"])
        mlflow.log_metric("recall", metrics["recall"])
        mlflow.log_metric("f1_score", metrics["f1_score"])

        # 8. Log artifacts
        mlflow.log_artifact(os.path.join(BASE_DIR, "reports", "figures", "confusion_matrix.png"))
        mlflow.log_artifact(os.path.join(BASE_DIR, "reports", "classification_report.txt"))

        # 9. Log the trained model
        mlflow.sklearn.log_model(model, "model")

        # 10. Save model locally too
        model_path = os.path.join(BASE_DIR, config["output"]["model_path"])
        joblib.dump(model, model_path)
        print("Model saved to", model_path)


if __name__ == "__main__":
    main()