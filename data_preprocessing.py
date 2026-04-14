import pandas as pd

df = pd.read_csv("titanic_dataset.csv")

df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

df.to_csv("processed_data.csv", index=False)

print("Preprocessing done")