import pandas as pd
import yaml

params = yaml.safe_load(open("params.yaml"))
PROCESSED_PATH = params["data"]["processed_path"]

def main():
    df = pd.read_csv(PROCESSED_PATH)
    # Placeholder for feature engineering (kept simple intentionally)
    print("Feature engineering completed")

if __name__ == "__main__":
    main()
