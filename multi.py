import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

adv = pd.read_csv("advertising.csv")

X = adv[['TV', 'Radio', 'Newspaper']]
Y = adv['Sales']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, random_state=42, test_size=0.2)

model = LinearRegression()
model.fit(X_train, Y_train)

Y_train_predict = model.predict(X_train)
Y_test_predict = model.predict(X_test)

# Calculate R2 scores correctly
r2train = r2_score(Y_train, Y_train_predict)
r2test = r2_score(Y_test, Y_test_predict)

print("Training R2 Score:", r2train)
print("Testing R2 Score:", r2test)

plt.scatter(Y_train, Y_train_predict, color='blue', label='Training Data')
plt.plot([Y_train.min(), Y_train.max()], [Y_train.min(), Y_train.max()],  label='Ideal Fit')
plt.title("Multiple Linear Regression: Training Data")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
