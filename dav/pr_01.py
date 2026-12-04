import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoding

da = pd.read_csv("data_001.csv")
da.drop("City",axis=1, inplace=True)
da

da2 = da.copy()
le = LabelEncoder()
sc = StandardScaler()

da2["Gender"] = le.fit_transform(da["Gender"])
da2["Department"] = le.fit_transform(da["Department"])
da2["Education"] = le.fit_transform(da["Education"])
da2["Attrition"] = le.fit_transform(da["Attrition"]) # here in palace of attrition we can write Status(yes/no)
da2.drop(columns = ["Employee_ID", "Name"], inplace=True)
da2.head()

# Encoding of Nominal Data (OneHotEncoding)
# Nominal Encoding (One-Hot Encoding)
ohe = OneHotEncoder(sparse_output=False, dtype=int)

encoded = ohe.fit_transform(da2[["Gender", "Department"]])

encoded_df = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(["Gender", "Department"]),
    index=da2.index
)

da2.drop(columns=["Gender", "Department"], inplace=True)

da2 = pd.concat([da2, encoded_df], axis=1)

da2.head()
# Now we will do the Missing Value Handling
da2["Age"].fillna(da["Age"].mean(), inplace=True)
da2["Age"] = da2["Age"].round().astype(int)
da2["Experience"].fillna(da["Experience"].median(),inplace=True)
da2["Salary"].fillna(da["Salary"].mode()[0], inplace=True)
da2["Performance_Score"].fillna(da["Performance_Score"].mode()[0], inplace=True)
da2.head()
