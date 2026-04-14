import pandas as pd

df = pd.read_csv("processed_data.csv")

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

df.to_csv("feature_data.csv", index=False)

print("Feature engineering done")