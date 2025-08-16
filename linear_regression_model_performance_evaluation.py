import pandas as pd
# SKLearn Prepocessing
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
# SKLearn Linear Regression Model
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
# SKLearn Linear Regression Model Evaluation Functions
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from math import sqrt
# Load Boston Housing Dataset
# boston_dataset = pd.read_excel("boston.xls")
boston_dataset = pd.read_csv("housing.csv")
# Show the features of the dataset
# print(boston_dataset.keys())
boston_dataset.head()
# Define the X (input) and Y (target) features
X = boston_dataset.drop("MEDV", axis=1)
Y = boston_dataset["MEDV"]
# Rescale the input features
scaler = MinMaxScaler(feature_range=(0,1))
X = scaler.fit_transform(X)
# Split the data into train (2/3) and test (1/3) sets
test_size = 0.33
seed = 7
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=test_size, random_state=seed)
# Build some models and check them against training data using R^2, MAE and RMSE
models = [ LinearRegression(), KNeighborsRegressor() ]
for model in models:
    model.fit(X_train, Y_train)
    predictions = model.predict(X_train)
    print(type(model).__name__)
    print("   R^2:", r2_score(Y_train, predictions))
    print("   MAE:", mean_absolute_error(Y_train, predictions))
    print("   RMSE:", sqrt(mean_squared_error(Y_train, predictions)))