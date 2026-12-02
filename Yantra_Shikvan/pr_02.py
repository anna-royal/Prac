import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

da = pd.read_csv("Ndata_02.csv")
# da = pd.DataFrame(data.data, columns = data.feature_names)
da = da.drop(["name","employee_group"], axis=1)
pear = da.corr(method="pearson")
print("Pearson's Correlation : ", pear)

sns.heatmap(pear, annot=True, cmap='RdPu')
plt.title("Pearson's Correlation Heatmap : ")
plt.show()

spearman = da.corr(method="spearman")
print(spearman)
sns.heatmap(spearman, annot=True, cmap="RdPu")
plt.title("Spearman's Correlation")
plt.show()

kendall = da.corr(method="kendall")
print(kendall)
sns.heatmap(kendall, annot=True, cmap="RdPu")
plt.title("kendall's Correlation")
plt.show()
