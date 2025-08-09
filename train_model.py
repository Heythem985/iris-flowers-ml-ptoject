# train_model.py
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score , confusion_matrix
from sklearn.preprocessing import StandardScaler

import joblib

# Load data
iris = load_iris()

X = iris.data
Y= iris.target
#split data into training and testing sets
x_train, x_test, y_train , y_test = train_test_split (X , Y, test_size=0.2, random_state=42)
# Preprocess data
scaler = StandardScaler ()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
# Train model
model = LogisticRegression(max_iter=200)
model.fit(x_train, y_train)
#evaluate model 
y_pred = model.predict(x_test)
#accuracy 
acc = accuracy_score(y_test,y_pred)
#confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
#Save model
joblib.dump(model, "iris_model.pkl")
joblib.dump(scaler, "scaler.pkl")



