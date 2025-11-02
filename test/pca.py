from sklearn.decomposition import PCA
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder


data = pd.read_csv("Iris.csv")

print(data.head())

X = data.drop(columns=['target'])
Y = data['target']

le = LabelEncoder()
Y_encoded = le.fit_transform(Y)

model = PCA(n_components=2)
X_pca = model.fit_transform(X)

print("Explained Variance Ratio",model.explained_variance_ratio_)

plt.scatter(X_pca[:,0],X_pca[:,1],c=Y_encoded,cmap='viridis')
plt.show()


