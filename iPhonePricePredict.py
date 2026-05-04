import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("iphone.csv")
lr = LinearRegression()

X = df["model"].values.reshape(-1,1)
y = df["price"]


lr.fit(X,y)

predicted_data = lr.predict([[18]])

print(lr.coef_)
print(lr.intercept_)
