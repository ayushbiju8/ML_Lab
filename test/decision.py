import pandas as pd
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score


data = pd.read_csv("Buy_Computer.csv")
print(data.head())

le = LabelEncoder()

X=data.drop(columns=['Buy_Computer'])
Y=data['Buy_Computer']
X_new=pd.get_dummies(X,drop_first=True)
print(X.head())
Y_new=le.fit_transform(Y)

x_train,x_test,y_train,y_test=train_test_split(X_new,Y_new,test_size=0.3,random_state=42)

model = DecisionTreeClassifier(criterion='entropy')
model.fit(x_train,y_train)

plt.figure(figsize=(12,8))
plot_tree(model,feature_names=X_new.columns,class_names=le.classes_,filled=True,rounded=True)
plt.show()

y_pred = model.predict(x_test)
acc =accuracy_score(y_test,y_pred)
print("Test Accuracy:", acc)
