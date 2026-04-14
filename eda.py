import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("processed_data.csv")

print(df['Survived'].value_counts())

df['Age'].hist()
plt.title("Age Distribution")
plt.savefig("age.png")
plt.close()

df['Fare'].hist()
plt.title("Fare Distribution")
plt.savefig("fare.png")
plt.close()

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.savefig("corr.png")
plt.close()