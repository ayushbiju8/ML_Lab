import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

data = pd.read_csv("Mall_Customers.csv")

x=data[['Annual Income (k$)','Spending Score (1-100)']]

model = KMeans(n_clusters=5,random_state=42)
model.fit(x)

y_pred = model.predict(x)

plt.scatter(x.iloc[y_pred==0,0],x.iloc[y_pred==0,1],c='red',label='cluster 0',s=50)
plt.scatter(x.iloc[y_pred==1,0],x.iloc[y_pred==1,1],c='blue',label='cluster 1',s=50)
plt.scatter(x.iloc[y_pred==2,0],x.iloc[y_pred==2,1],c='green',label='cluster 2',s=50)
plt.scatter(x.iloc[y_pred==3,0],x.iloc[y_pred==3,1],c='orange',label='cluster 3',s=50)
plt.scatter(x.iloc[y_pred==4,0],x.iloc[y_pred==4,1],c='violet',label='cluster 4',s=50)

plt.scatter(model.cluster_centers_[:,0],model.cluster_centers_[:,1],c='Black',s=500,label='Centroid',marker='X')

plt.legend()
plt.show()