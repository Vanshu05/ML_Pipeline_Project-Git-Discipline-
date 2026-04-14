import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("processed_data.csv")

print(df['Survived'].value_counts())

df['Age'].hist()
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.close()

print(df.corr())