import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

da = pd.read_csv("Ndata_02.csv")

x = da.drop(columns=["emp_id", "name","employee_group"])
y = da["employee_group"]
feature_names = x.columns
sc = StandardScaler()
x_scaled = sc.fit_transform(x)
pca = PCA(n_components = 2)
x_pca = pca.fit_transform(x_scaled)

print("Principal Components : ")
print(x_pca[:10])

#Diagram
plt.figure(figsize=(8,6))
colors = ["red", "green", "blue"]

for target , color in zip(y.unique(), colors):
  plt.scatter(x_pca[y==target, 0], x_pca[y==target, 1], c=color, label=target)

plt.xlabel("Principal component 1")
plt.ylabel("Principle Component 2")
plt.title("2 Components PCA")
plt.legend()
plt.grid(True)
plt.show()
