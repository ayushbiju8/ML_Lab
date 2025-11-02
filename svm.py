import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# df = pd.read_csv("data.csv")  # Uncomment this to load your own data

# Example data (2D for easy plotting)
data=pd.read_csv('Iris.csv')
x=data[['sepal length (cm)','petal length (cm)']]
y=data['target']

le=LabelEncoder()
y_new=le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    x, y_new, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = SVC(kernel='linear', probability=True)
model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

# --- CONFUSION MATRIX ---
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues')
plt.title('SVM Confusion Matrix')
plt.show()

# --- DECISION BOUNDARY ---
plt.figure(figsize=(8, 6))
x_min, x_max = X_train_scaled[:, 0].min() - 1, X_train_scaled[:, 0].max() + 1
y_min, y_max = X_train_scaled[:, 1].min() - 1, X_train_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = model.predict(np.c_[xx.ravel(), yy.ravel()]) 
Z = Z.reshape(xx.shape)

# Fill background according to decision regions
plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')

# Plot the training points
plt.scatter(X_train_scaled[:, 0], X_train_scaled[:, 1],
            c=y_train, edgecolors='k', cmap='coolwarm')
plt.title("SVM Decision Boundary")
plt.xlabel("Feature 1 (scaled)")
plt.ylabel("Feature 2 (scaled)")
plt.show()