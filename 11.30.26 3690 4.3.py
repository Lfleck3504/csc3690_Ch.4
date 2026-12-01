import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


filePath = r"C:\Users\lflec\Downloads\car\CAR DETAILS FROM CAR DEKHO.csv"
data = pd.read_csv(filePath)

print("Dataset:")
print(data.head())
print("\nDataset Information:")
print(data.info())


data = data.dropna()
data = data.drop_duplicates()
# Remove vehicle name
data = data.drop(columns=["name"])
# Convert categorical variables into numerical values
data = pd.get_dummies(data, drop_first=True)
X = data.drop(columns=["selling_price"])
y = data["selling_price"]
#Split Dataset (80% Training, 20% Testing)
XTrain, XTest, yTrain, yTest = train_test_split(
    X, y, test_size=0.11302026, random_state=3690
)

model = LinearRegression()
model.fit(XTrain, yTrain)
yPred = model.predict(XTest)


print("\nModel Evaluation:")
print("Mean Absolute Error:", mean_absolute_error(yTest, yPred))
print("Mean Squared Error:", mean_squared_error(yTest, yPred))
print("Root Mean Squared Error:", np.sqrt(mean_squared_error(yTest, yPred)))
print("R² Score:", r2_score(yTest, yPred))


results = pd.DataFrame({ "Actual Price": yTest,"Predicted Price":yPred})

print("\nActual vs. Predicted Prices:")
print(results.head(10))


plt.figure(figsize=(6, 6))
plt.scatter(yTest, yPred, alpha=0.5)
plt.plot(
    [yTest.min(), yTest.max()],
    [yTest.min(), yTest.max()],
    color="red",
    linestyle="--"
)
plt.xlabel("Actual Car Price")
plt.ylabel("Predicted Car Price")
plt.title("Linear Regression: Actual vs. Predicted Car Prices")
plt.grid(True)
plt.show()