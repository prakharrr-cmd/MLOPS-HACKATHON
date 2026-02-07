import pandas as pd
import yaml
import os

params = yaml.safe_load(open("params.yaml"))

RAW_PATH = params["data"]["raw_path"]
PROCESSED_PATH = params["data"]["processed_path"]

def main():
    df = pd.read_csv(RAW_PATH)

    # Encode categorical variables
    df = pd.get_dummies(df, drop_first=True)

    os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)

    print("Preprocessing completed:", df.shape)

if __name__ == "__main__":
    main()
