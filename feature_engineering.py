import pandas as pd

df = pd.read_csv("processed_data.csv")

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
df['FarePerPerson'] = df['Fare'] / df['FamilySize']
df['AgeGroup'] = pd.cut(df['Age'], bins=5, labels=False)

df.to_csv("feature_data.csv", index=False)