from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import pandas as pd

data = pd.read_csv("Mall_Customers.csv")
x=data[['Annual Income (k$)','Spending Score (1-100)']]

wcss=[]
for i in range(1,11):
    model = KMeans(n_clusters=i,random_state=42)
    model.fit(x)
    wcss.append(model.inertia_)
plt.plot(range(1,11),wcss)
plt.show()


model = KMeans(n_clusters=3,random_state=42)

y_pred = model.fit_predict(x)

plt.scatter(x.iloc[y_pred==0,0],x.iloc[y_pred==0,1],color='red',label='Cluster 0')
plt.scatter(x.iloc[y_pred==1,0],x.iloc[y_pred==1,1],color='blue',label='Cluster 1')
plt.scatter(x.iloc[y_pred==2,0],x.iloc[y_pred==2,1],color='green',label='Cluster 2')
# plt.scatter(x.iloc[y_pred==3,0],x.iloc[y_pred==3,1],color='orange',label='Cluster 3')
# plt.scatter(x.iloc[y_pred==4,0],x.iloc[y_pred==4,1],color='purple',label='Cluster 4')

plt.scatter(model.cluster_centers_[:,0],model.cluster_centers_[:,1],c='yellow',s=100,marker='X')
plt.legend()

plt.show()



