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
# feature selection
sel_feat = []
for c in spearman:
    status = True
    for f in sel_feat:
        if spearman.loc[c,f] > 0.9:
            status = False
            break
        if status:
            sel_feat.append(c)
print(sel_feat)
n_data = da[sel_feat]
print(n_data)


kendall = da.corr(method="kendall")
print(kendall)
sns.heatmap(kendall, annot=True, cmap="RdPu")
plt.title("kendall's Correlation")
plt.show()
# feature selection
sel_ken = []
for c in kendall:
    status = True
    for f in sel_ken:
        if kendall.loc[c,f] > 0.9:
            status = False
            break
        if status:
            sel_ken.append(c)
print(sel_ken)
k_data = da[sel_ken]
print(k_data)
