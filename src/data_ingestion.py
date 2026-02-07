import pandas as pd
import os
import yaml

params = yaml.safe_load(open("params.yaml"))

RAW_PATH = params["data"]["raw_path"]

def main():
    os.makedirs(os.path.dirname(RAW_PATH), exist_ok=True)
    df = pd.read_csv(RAW_PATH)
    print("Data ingested successfully:", df.shape)

if __name__ == "__main__":
    main()
