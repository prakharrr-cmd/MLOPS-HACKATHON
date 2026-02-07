import os
import numpy as np
import pandas as pd
import pickle
import json
import logging
import yaml
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Ensure logs directory exists
log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)

# Logging configuration
logger = logging.getLogger('model_evaluation')
logger.setLevel(logging.DEBUG)

# Prevent adding duplicate handlers when the module is re-run
if not logger.handlers:
    console_handler = logging.StreamHandler()
    file_handler = logging.FileHandler(os.path.join(log_dir, 'model_evaluation.log'))

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


def load_params(params_path: str) -> dict:
    """Load parameters from params.yaml"""
    if not os.path.exists(params_path):
        logger.error("Params file not found: %s", params_path)
        raise FileNotFoundError(params_path)

    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug("Parameters loaded successfully from %s", params_path)
        return params
    except Exception as e:
        logger.error("Error loading params: %s", e)
        raise


def load_model(file_path: str):
    """Load trained model"""
    if not os.path.exists(file_path):
        logger.error("Model file not found: %s", file_path)
        raise FileNotFoundError(file_path)

    try:
        with open(file_path, 'rb') as file:
            model = pickle.load(file)
        logger.debug("Model loaded from %s", file_path)
        return model
    except Exception as e:
        logger.error("Error loading model: %s", e)
        raise


def load_data(file_path: str) -> pd.DataFrame:
    """Load processed dataset"""
    if not os.path.exists(file_path):
        logger.error("Data file not found: %s", file_path)
        raise FileNotFoundError(file_path)

    try:
        df = pd.read_csv(file_path)
        logger.debug("Data loaded from %s", file_path)
        return df
    except Exception as e:
        logger.error("Error loading data: %s", e)
        raise


def preprocess_data(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Basic preprocessing: drop NA, one-hot encode categorical columns."""
    df = df.dropna()
    obj_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if obj_cols:
        df = pd.get_dummies(df, columns=obj_cols, drop_first=True)
    return df


def train_and_save_model(X_train, y_train, params, model_path):
    """Train RandomForestRegressor and save to model_path."""
    model_params = params.get('model', {})
    rf = RandomForestRegressor(
        n_estimators=model_params.get('n_estimators', 100),
        max_depth=model_params.get('max_depth', None),
        random_state=model_params.get('random_state', 42)
    )
    rf.fit(X_train, y_train)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(rf, f)
    logger.info(f"Model trained and saved to {model_path}")
    return rf


def evaluate_model(model, X_test, y_test) -> dict:
    """Evaluate regression model"""
    try:
        # Ensure array-like inputs
        X_test_np = np.asarray(X_test)
        y_test_np = np.asarray(y_test)

        # Model prediction
        y_pred = model.predict(X_test_np)
        y_pred = np.asarray(y_pred)

        # Flatten if needed
        y_test_np = y_test_np.ravel()
        y_pred = y_pred.ravel()

        rmse = mean_squared_error(y_test_np, y_pred, squared=False)
        mae = mean_absolute_error(y_test_np, y_pred)
        r2 = r2_score(y_test_np, y_pred)

        metrics = {
            "rmse": rmse,
            "mae": mae,
            "r2_score": r2
        }

        logger.debug("Evaluation metrics calculated: %s", metrics)
        return metrics
    except Exception as e:
        logger.error("Error during model evaluation: %s", e)
        raise


def save_metrics(metrics: dict, file_path: str) -> None:
    """Save metrics to JSON"""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        # Convert numpy types to native Python types for JSON serialization
        def convert_values(obj):
            if isinstance(obj, dict):
                return {k: convert_values(v) for k, v in obj.items()}
            if isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            return obj

        serializable_metrics = convert_values(metrics)

        with open(file_path, 'w') as file:
            json.dump(serializable_metrics, file, indent=4)
        logger.debug("Metrics saved at %s", file_path)
    except Exception as e:
        logger.error("Error saving metrics: %s", e)
        raise


def _align_features_to_model(model, X: pd.DataFrame) -> pd.DataFrame:
    """Attempt to align input dataframe columns to what the model expects.
    If the fitted model exposes feature names (feature_names_in_), use them.
    Missing columns will be added with zeros; extra columns will be left as-is.
    Also apply simple one-hot encoding to categorical columns so that fitted pipelines
    that expect dummies are more likely to work.
    """
    X_proc = X.copy()

    # One-hot encode object / category columns (simple approach)
    obj_cols = X_proc.select_dtypes(include=['object', 'category']).columns.tolist()
    if obj_cols:
        X_proc = pd.get_dummies(X_proc, columns=obj_cols, drop_first=True)
        logger.debug("Applied one-hot encoding to columns: %s", obj_cols)

    # Align to feature names if available
    if hasattr(model, 'feature_names_in_'):
        expected = list(model.feature_names_in_)
        for col in expected:
            if col not in X_proc.columns:
                X_proc[col] = 0
        X_proc = X_proc[expected]
        logger.debug("Aligned features to model.feature_names_in_")
    elif hasattr(model, 'n_features_in_'):
        expected_len = int(model.n_features_in_)
        if X_proc.shape[1] != expected_len:
            logger.warning("Number of features (%d) does not match model.n_features_in_ (%d).", X_proc.shape[1], expected_len)
    return X_proc


def main():
    try:
        params = load_params("params.yaml")

        model_path = os.path.join('models', 'model.pkl')
        data_path = params.get("data", {}).get("processed_path", "data/processed/processed.csv")
        target = params.get("data", {}).get("target")
        raw_path = params.get("data", {}).get("raw_path", "data/raw/student_data.csv")

        # If model file does not exist, train it
        if not os.path.exists(model_path):
            logger.info("Model file not found. Training new model.")
            # Load raw data
            if not os.path.exists(raw_path):
                raise FileNotFoundError(f"Raw data file not found: {raw_path}")
            df_raw = pd.read_csv(raw_path)
            if target not in df_raw.columns:
                raise KeyError(f"Target column '{target}' not found in raw data.")
            df_proc = preprocess_data(df_raw, target)
            X = df_proc.drop(columns=[target])
            y = df_proc[target]
            split_params = params.get('split', {})
            test_size = split_params.get('test_size', 0.2)
            random_state = split_params.get('random_state', 42)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
            # Save processed test set for evaluation
            os.makedirs(os.path.dirname(data_path), exist_ok=True)
            pd.concat([X_test, y_test], axis=1).to_csv(data_path, index=False)
            model = train_and_save_model(X_train, y_train, params, model_path)
        else:
            model = load_model(model_path)

        # Load processed data for evaluation
        data = load_data(data_path)
        if target not in data.columns:
            raise KeyError(f"Target column '{target}' not found in processed data.")
        X = data.drop(columns=[target])
        y = data[target]
        X_aligned = _align_features_to_model(model, X)
        metrics = evaluate_model(model, X_aligned, y)
        reports_path = os.path.join('reports', 'metrics.json')
        save_metrics(metrics, reports_path)
        logger.info("Model evaluation completed successfully")
        logger.info("Metrics: %s", metrics)
    except Exception as e:
        logger.exception("Model evaluation failed")
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
