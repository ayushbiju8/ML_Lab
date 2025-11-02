import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

data = pd.read_csv('icecream.csv')

X = data[['Temperature']]
y = data['IceCreamSales']

degree = 3
poly = PolynomialFeatures(degree=degree)
X_poly = poly.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))

# X_range = np.linspace(X.min(),X.max(),100).reshape(-1,1)



X_range = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
X_range_poly = poly.transform(X_range)
y_range_pred = model.predict(X_range_poly)

plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X_range, y_range_pred, color='red', label=f'Polynomial Regression (degree={degree})')
plt.title("Polynomial Regression Example")
plt.xlabel("Temperature")
plt.ylabel("Ice Cream Sales")
plt.legend()
plt.grid(True)
plt.show()
