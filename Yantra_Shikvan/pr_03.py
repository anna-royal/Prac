import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder

# Load dataset
da = pd.read_csv("employee_01.csv")

# Encode categorical columns
le = LabelEncoder()

da['dept'] = le.fit_transform(da['dept'])
da['gender'] = le.fit_transform(da['gender'])

# Features and target
x = da.drop(columns=['emp_id', 'name', 'salary'])
y = da['salary']

# K-Fold
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Decision Tree Regression
Model1 = DecisionTreeRegressor(random_state=42)

# R² score
scores = cross_val_score(
    Model1,
    x,
    y,
    cv=kf,
    scoring='r2'
)

print("Scores for each fold:", scores)
print(f"Mean R² Score : {np.mean(scores):.3f}")
print(f"Standard Deviation : {np.std(scores):.3f}")
