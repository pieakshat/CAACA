import pandas as pd


class DataIngestionAgent:
    def load_dataset(self, csv_path: str) -> pd.DataFrame:
        print(f"Loading dataset from {csv_path}")
        try:
            df = pd.read_csv(csv_path)
            print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns.")
            return df
        except FileNotFoundError:
            print(f"Error: File not found at {csv_path}")
            return pd.DataFrame()
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return pd.DataFrame()
