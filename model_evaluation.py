import pandas as pd
import pickle
from sklearn.metrics import accuracy_score

df = pd.read_csv("feature_data.csv")

X = df.drop('Survived', axis=1)
y = df['Survived']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))