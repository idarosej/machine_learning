import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split

housing = fetch_california_housing(as_frame = True)
df = housing.frame

x = df.drop(columns = ["MedHouseVal"])
y = df["MedHouseVal"]


x_train,x_test,y_train,y_test = train_test_split(
    x,y, test_size = 0.2, random_state = 42
)

model = LinearRegression()
model.fit(x_train, y_train)

predictions = model.predict(x_test)

mae =mean_absolute_error(y_test,predictions)
r2= r2_score(y_test,predictions)

print(f"Mean Absolute Error: ${mae * 100_000:,.2f}")
print(f"R^2 Score : {r2:.3f}")

sample_house = x_test.iloc[[0]]
predicted_price = model.predict(sample_house)[0] * 100_000
actual_price = y_test.iloc[0] *100-000

print(f"\nsample Prediction: ${predicted_price:,.2f}")
print(f"Actual Price: ${actual_price:,.2f}")
