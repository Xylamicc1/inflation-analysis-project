import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------
# 1. LOAD DATA
# -------------------------------
df = pd.read_excel("dataset.xlsx")

print(df.head())
print(df.info())
print(df.isnull().sum())

# -------------------------------
# 2. DATA CLEANING
# -------------------------------
# create date column from year and month
df['date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'], errors='coerce')

# remove rows where CPI index is missing
df = df.dropna(subset=['index'])

# remove rows where inflation is missing (separate dataset)
inflation_df = df.dropna(subset=['inflation'])

# create date column
df['date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'], errors='coerce')

# keep important data
df = df.dropna(subset=['index'])

# separate inflation data
inflation_df = df.dropna(subset=['inflation'])

yearly_inflation = inflation_df.groupby('year')['inflation'].mean()
yearly_index = df.groupby('year')['index'].mean()

inflation_df = df.dropna(subset=['inflation'])

yearly_inflation = inflation_df.groupby('year')['inflation'].mean()

import matplotlib.pyplot as plt

plt.plot(yearly_inflation)
plt.xlabel("Year")
plt.ylabel("Average Inflation")
plt.title("Inflation Trend Over Years")
plt.show()

yearly_index = df.groupby('year')['index'].mean()

# -------------------------------
# 3. GROUPING
# -------------------------------
yearly_index = df.groupby('year')['index'].mean()
yearly_inflation = inflation_df.groupby('year')['inflation'].mean()

# -------------------------------
# 📊 GRAPH 1: CPI TREND
# -------------------------------
plt.plot(yearly_index)
plt.xlabel("Year")
plt.ylabel("CPI Index")
plt.title("CPI Index Trend Over Years")
plt.show()

# -------------------------------
# 📊 GRAPH 2: INFLATION TREND
# -------------------------------
plt.plot(yearly_inflation)
plt.xlabel("Year")
plt.ylabel("Inflation")
plt.title("Inflation Trend Over Years")
plt.show()

# -------------------------------
# 📊 GRAPH 3: BAR CHART
# -------------------------------
yearly_inflation.plot(kind='bar')
plt.xlabel("Year")
plt.ylabel("Average Inflation")
plt.title("Year-wise Inflation Comparison")
plt.show()

# -------------------------------
# 📊 GRAPH 4: MONTHLY TREND
# -------------------------------
monthly_inflation = inflation_df.groupby('date')['inflation'].mean()

plt.plot(monthly_inflation)
plt.xlabel("Date")
plt.ylabel("Inflation")
plt.title("Monthly Inflation Trend")
plt.show()

# -------------------------------
# 📊 GRAPH 5: SCATTER PLOT
# -------------------------------
plt.scatter(inflation_df['year'], inflation_df['inflation'])
plt.xlabel("Year")
plt.ylabel("Inflation")
plt.title("Year vs Inflation")
plt.show()

# -------------------------------
# 📊 GRAPH 6: MOVING AVERAGE
# -------------------------------
moving_avg = monthly_inflation.rolling(window=6).mean()

plt.plot(monthly_inflation, label='Actual')
plt.plot(moving_avg, label='Moving Avg')
plt.legend()
plt.title("Moving Average of Inflation")
plt.show()

# -------------------------------
# 🤖 ML PART (LINEAR REGRESSION)
# -------------------------------
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df_ml = df[['year', 'index']].dropna()

X = df_ml[['year']]
y = df_ml['index']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Prediction
future = pd.DataFrame({'year': [2030]})
prediction = model.predict(future)

print("Predicted CPI (2030):", prediction[0])

# -------------------------------
# 📊 GRAPH 7: ML REGRESSION
# -------------------------------
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Year")
plt.ylabel("CPI Index")
plt.title("Linear Regression (Year vs CPI)")
plt.show()