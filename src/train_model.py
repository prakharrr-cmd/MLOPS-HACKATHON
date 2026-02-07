import os
import yaml
import pickle
import pandas as pd
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# Load params
params = yaml.safe_load(open("params.yaml"))

def main():
    data_path = params["data"]["processed_path"]
    target = params["data"]["target"]

    df = pd.read_csv(data_path)

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["split"]["test_size"],
        random_state=params["split"]["random_state"]
    )

    model = RandomForestRegressor(
        n_estimators=params["model"]["n_estimators"],
        max_depth=params["model"]["max_depth"],
        random_state=params["model"]["random_state"]
    )

    mlflow.set_experiment("Student_Performance_MLOps")

    with mlflow.start_run(run_name="random_forest_regression"):
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        rmse = mean_squared_error(y_test, preds, squared=False)

        # Log params & metrics
        mlflow.log_params(params["model"])
        mlflow.log_metric("rmse", rmse)

        # Save model locally
        os.makedirs("models", exist_ok=True)
        model_path = "models/model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)

        # 🔥 SAFE MLflow logging (artifact, not registry)
        mlflow.log_artifact(model_path)

        print("Model training & logging completed")

if __name__ == "__main__":
    main()
