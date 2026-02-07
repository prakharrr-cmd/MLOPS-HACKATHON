import pandas as pd
import yaml
import pickle
import os
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

params = yaml.safe_load(open("params.yaml"))

def main():
    df = pd.read_csv(params["data"]["processed_path"])
    target = params["data"]["target"]

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["split"]["test_size"],
        random_state=params["split"]["random_state"]
    )

    with mlflow.start_run():
        model = RandomForestRegressor(
            n_estimators=params["model"]["n_estimators"],
            max_depth=params["model"]["max_depth"],
            random_state=params["model"]["random_state"]
        )

        model.fit(X_train, y_train)

        os.makedirs("models", exist_ok=True)
        with open("models/model.pkl", "wb") as f:
            pickle.dump(model, f)

        mlflow.log_params(params["model"])
        mlflow.sklearn.log_model(model, "model")

if __name__ == "__main__":
    main()
