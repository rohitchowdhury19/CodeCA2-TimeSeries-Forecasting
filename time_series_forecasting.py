# Time Series Sales Forecasting
# Student: Rohit Chowdhury
# Roll: 10200123037
# Subject: DWDM (PECIT602B)
# ==========================================
importpandasaspd
importnumpyasnp
importmatplotlib.pyplotasplt
fromsklearn.metricsimportmean_absolute_error, mean_squared_error
fromstatsmodels.tsa.arima.modelimportARIMA
# -----------------------------------------
# 1. Load Dataset
# -----------------------------------------
df=pd.read_csv("dataset/monthly_sales.csv")
df["Month"] =pd.to_datetime(df["Month"])
df.set_index("Month", inplace=True)
print("Dataset Preview:")
print(df.head())
# -----------------------------------------
# 2. Plot Original Time Series
# -----------------------------------------
plt.figure()
plt.plot(df["Sales"])
plt.title("Monthly Sales Trend")
plt.xlabel("Year")
plt.ylabel("Sales")
plt.show()
# -----------------------------------------
# 3. Train-Test Split (Last 6 months test)
# -----------------------------------------
train=df[:-6]
test=df[-6:]
# -----------------------------------------
# 4. ARIMA Model
# -----------------------------------------
model=ARIMA(train["Sales"], order=(1,1,1))
model_fit=model.fit()
forecast=model_fit.forecast(steps=6)
# -----------------------------------------
# 5. Evaluation
# -----------------------------------------
mae=mean_absolute_error(test["Sales"], forecast)
mse=mean_squared_error(test["Sales"], forecast)
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
# -----------------------------------------
# 6. Plot Forecast vs Actual
# -----------------------------------------
plt.figure()
plt.plot(train.index, train["Sales"], label="Training Data")
plt.plot(test.index, test["Sales"], label="Actual Sales")
plt.plot(test.index, forecast, label="Forecasted Sales")
plt.legend()
plt.title("Sales Forecast vs Actual")
plt.xlabel("Year")
plt.ylabel("Sales")
plt.show()
print("Forecasting Completed Successfully.")