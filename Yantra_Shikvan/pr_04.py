import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

# Load dataset
da = pd.read_csv("employee_pca_large.csv")

# Encode categorical variables
le = LabelEncoder()
da['dept'] = le.fit_transform(da['dept'])
da['gender'] = le.fit_transform(da['gender'])

# Select features
x = da.drop(columns=["emp_id", "name", "salary"])
y = da["salary"]

# Standardize features
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# Apply PCA
pca = PCA(n_components=2)
x_pca = pca.fit_transform(x_scaled)

# Display explained variance
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Explained Variance:")
print(sum(pca.explained_variance_ratio_))

# PCA visualization
plt.figure(figsize=(8, 6))

plt.plot(x_pca[:, 0], x_pca[:, 1], 'o')

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Visualization of Employee Data")

plt.grid(True)
plt.show()
