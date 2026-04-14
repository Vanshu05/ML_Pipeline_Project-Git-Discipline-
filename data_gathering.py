import pandas as pd

print("Loading data...")
df = pd.read_csv("titanic_dataset.csv")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())