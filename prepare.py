import pandas as pd
import numpy as np
from datetime import datetime
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
# Raw data (replace with your actual data)
data = {
    'Date': ['Jan-16', 'Mar-17', 'Apr-17', 'May-17', 'Jun-17', 'Jul-17', 'Aug-17', 'Sep-17',
             'Oct-17', 'Nov-17', 'Dec-17', 'Jan-18', 'Feb-18', 'Mar-18', 'Apr-18', 'May-18',
             'Jun-18', 'Jul-18', 'Aug-18', 'Sep-18', 'Oct-18', 'Nov-18', 'Dec-18', 'Jan-19',
             'Feb-19', 'Mar-19', 'Apr-19', 'May-19', 'Jun-19', 'Jul-19', 'Aug-19', 'Sep-19',
             'Oct-19', 'Nov-19', 'Dec-19', 'Jan-20', 'Feb-20', 'Mar-20', 'Apr-20', 'May-20',
             'Jun-20', 'Jul-20', 'Aug-20', 'Sep-20', 'Oct-20', 'Nov-20', 'Dec-20', 'Jan-21',
             'Feb-21', 'Mar-21', 'Apr-21', 'May-21', 'Jun-21', 'Jul-21', 'Aug-21', 'Sep-21',
             'Oct-21', 'Nov-21', 'Dec-21', '22-Jan', '22-Feb', '22-Mar', '22-Apr', '22-May',
             '22-Jun', '22-Jul', '22-Aug', '22-Sep', '22-Oct', '22-Nov', '22-Dec', 'Jan-23',
             'Feb-23', 'Match-23', 'Apr-23', 'May-23', 'Jun-23', 'Jul-23', 'Aug-23', 'Sep-23',
             'Oct-23', 'Nov-23', 'Dec-23', 'Jan-24', 'feb-24', 'march-24', 'apri-24', 'may-24',
             'june-24', 'july-24', 'aug-24', 'sept-24', 'oct-24', 'nov-24', 'dev-24'],
    'Price': [92.5, 144.9, 145, 145, 145, 145, 143.5, 142.9, 144.56, 144.73, 168, 203.25,
              147.06, 169.41, 145.31, 146.94, 147.19, 147.19, 146.13, 148.05, 144.87, 145.07,
              145, 144.44, 143.06, 145, 145, 145.12, 145, 145.6, 145, 145.8, 145, 145.38,
              145, 145, 145.08, 144.82, 126.67, 125, 124.38, 140.3, 149.4, 160.91, 160.75,
              167.55, 163.73, 163.78, 164.85, 165.53, 165.5, 164.5, 164.53, 164.25, 164.75,
              165.06, 163.78, 165.25, 163, 163.69, 166.78, 172.81, 169.2, 165, 165.2, 185.08,
              177.88, 163.78, 185.71, 197.5, 200, 206.54, 280.57, 241.9, 227.69, 212.69,
              540.91, 618.46, 623.07, 625.84, 640.45, 631.33, 776.54, 776.54, 650.83, 651.25,
              647.14, 730, 670.63, 742.22, 865.88, 1016.92, 1184.83, 1214.17, 1189.12]
}

df = pd.DataFrame(data)

# --- DATA CLEANING ---
# 1. Fix typos in 'Date' (e.g., 'Match-23' → 'Mar-23', 'apri-24' → 'Apr-24')
df['Date'] = df['Date'].str.replace('Match-23', 'Mar-23')  # Fix typo
df['Date'] = df['Date'].str.replace('apri-24', 'Apr-24')   # Fix typo
df['Date'] = df['Date'].str.replace('dev-24', 'Dec-24')    # Fix typo

# 2. Standardize date format (e.g., '22-Jan' → 'Jan-22')
def fix_date(d):
    if '-' in d and len(d.split('-')[0]) == 2:  # e.g., '22-Jan' → 'Jan-22'
        parts = d.split('-')
        return f"{parts[1]}-{parts[0]}"
    return d
df['Date'] = df['Date'].apply(fix_date)

# 3. Convert to datetime (handle 'feb-24' vs 'Feb-24' case-insensitive)
df['Date'] = pd.to_datetime(df['Date'], format='%b-%y', errors='coerce')

# 4. Drop rows with invalid dates (if any)
df = df.dropna(subset=['Date'])

# 5. Ensure 'Price' is numeric (handle non-numeric entries if any)
df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
df = df.dropna(subset=['Price'])  # Drop rows with missing prices

# 6. Sort by date
df = df.sort_values('Date').reset_index(drop=True)

# --- CALCULATE MONTHS SINCE START ---
df['Months'] = (df['Date'] - df['Date'].min()).dt.days // 30

# Display cleaned data
print("Cleaned Data Sample:")
print(df.head())
print("\nData Types:")
print(df.dtypes)

# Scale the 'Months' and 'Price' data
scaler_months = MinMaxScaler()
scaler_price = MinMaxScaler()

df['Months_scaled'] = scaler_months.fit_transform(df[['Months']])
df['Price_scaled'] = scaler_price.fit_transform(df[['Price']])

# Split into training and test sets
X = df[['Months_scaled']]
y = df['Price_scaled']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Processed Data Sample:")
print(df[['Date', 'Months', 'Price', 'Months_scaled', 'Price_scaled']].head())

# Build model
model = Sequential()
model.add(Dense(1, input_shape=(1,)))
model.compile(optimizer=Adam(learning_rate=0.1), loss='mse')

# Train model
history = model.fit(X_train, y_train, epochs=100, validation_split=0.2, verbose=0)

print("\nModel Summary:")
model.summary()

# Predict on all data
df['Predicted_scaled'] = model.predict(X)
df['Predicted'] = scaler_price.inverse_transform(df[['Predicted_scaled']])

# Plot
plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['Price'], 'b-', label='Actual Price')
plt.plot(df['Date'], df['Predicted'], 'r--', label='Predicted Price')
plt.title('Actual vs Predicted Prices')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.show()

import joblib

model.save("price_prediction_model.keras")
joblib.dump(scaler_months, "scaler_months.pkl")
joblib.dump(scaler_price, "scaler_price.pkl")

print("Model and scalers saved for future predictions!")