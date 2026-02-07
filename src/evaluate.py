import pandas as pd
import pickle
import yaml
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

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

    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)

    preds = model.predict(X_test)

    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    with mlflow.start_run():
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("r2_score", r2)

    print("Evaluation completed")

if __name__ == "__main__":
    main()
