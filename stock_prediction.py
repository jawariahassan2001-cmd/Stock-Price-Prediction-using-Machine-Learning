import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ── STEP 1: Load Stock Data ───────────────────────────────
print("Downloading Apple stock data...")
df = yf.download('AAPL', start='2023-01-01', end='2024-12-31')

print(f"\nShape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print("\nFirst 5 rows:")
print(df.head())
print("\nInfo:")
df.info()
print("\nDescribe:")
print(df.describe())

# ── STEP 2: Prepare Features & Target ────────────────────
# Features (what we use to predict)
# Target  (what we want to predict)

df = df.dropna()  # Remove any missing values

X = df[['Open', 'High', 'Low', 'Volume']]  # Features
y = df['Close']                              # Target

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# ── STEP 3: Split Data into Train & Test ─────────────────
# 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False  # shuffle=False keeps time order!
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")

# ── STEP 4: Train Linear Regression Model ────────────────
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_test)

# ── STEP 5: Train Random Forest Model ────────────────────
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

# ── STEP 6: Evaluate Both Models ─────────────────────────
print("\n" + "="*50)
print("MODEL PERFORMANCE")
print("="*50)

print("\n📈 Linear Regression:")
print(f"  MAE  : {mean_absolute_error(y_test, lr_predictions):.4f}")
print(f"  R²   : {r2_score(y_test, lr_predictions):.4f}")

print("\n🌲 Random Forest:")
print(f"  MAE  : {mean_absolute_error(y_test, rf_predictions):.4f}")
print(f"  R²   : {r2_score(y_test, rf_predictions):.4f}")

# ── STEP 7: Plot Actual vs Predicted ─────────────────────

# Plot 1: Linear Regression
plt.figure(figsize=(12, 5))
plt.plot(y_test.values, label='Actual Price', color='black', linewidth=1.5)
plt.plot(lr_predictions, label='Linear Regression Predicted',
         color='blue', linestyle='--', linewidth=1.5)
plt.title('Apple Stock — Actual vs Predicted (Linear Regression)', fontsize=13, fontweight='bold')
plt.xlabel('Trading Days')
plt.ylabel('Closing Price (USD)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Plot 2: Random Forest
plt.figure(figsize=(12, 5))
plt.plot(y_test.values, label='Actual Price', color='black', linewidth=1.5)
plt.plot(rf_predictions, label='Random Forest Predicted',
         color='green', linestyle='--', linewidth=1.5)
plt.title('Apple Stock — Actual vs Predicted (Random Forest)', fontsize=13, fontweight='bold')
plt.xlabel('Trading Days')
plt.ylabel('Closing Price (USD)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Plot 3: Both models together
plt.figure(figsize=(12, 5))
plt.plot(y_test.values, label='Actual Price', color='black', linewidth=2)
plt.plot(lr_predictions, label='Linear Regression', color='blue', linestyle='--')
plt.plot(rf_predictions, label='Random Forest', color='green', linestyle='-.')
plt.title('Apple Stock — Model Comparison', fontsize=13, fontweight='bold')
plt.xlabel('Trading Days')
plt.ylabel('Closing Price (USD)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print("\n✅ All done!")