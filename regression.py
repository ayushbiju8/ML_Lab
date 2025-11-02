import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score,mean_squared_error,r2_score

adv = pd.read_csv("advertising.csv")

X = adv[['TV']]
Y = adv['Sales']

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,random_state=42,test_size=0.2)

model = LinearRegression()
model.fit(X_train,Y_train)

Y_train_predict = model.predict(X_train)
Y_test_predict = model.predict(X_test)

r2train = r2_score(Y_train,Y_train_predict)
r2test = r2_score(Y_train,Y_train_predict)

plt.scatter(X_train,Y_train,color='blue',label='Training Data')
plt.plot(X_train,Y_train_predict,color='red',label='Prediction')
plt.title("Regression")
plt.xlabel("X-axiz")
plt.ylabel("Y-axiz")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()