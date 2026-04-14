import pandas as pd
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("titanic_dataset.csv")

df.drop(['Name', 'Ticket', 'Cabin'], axis=1, inplace=True, errors='ignore')

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

df.to_csv("processed_data.csv", index=False)