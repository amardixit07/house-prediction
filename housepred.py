# ==============================================================================
# 1. IMPORTING LIBRARIES
# ==============================================================================
# Zaroori libraries import kar rahe hain
import numpy as np          # numerical operations ke liye
import pandas as pd         # data handling ke liye
import matplotlib.pyplot as plt   # graphs banane ke liye
import seaborn as sns       # advanced graphs (heatmap etc.)
from sklearn.model_selection import train_test_split  # data split karne ke liye
from xgboost import XGBRegressor   # ML model (XGBoost)
from sklearn import metrics        # model evaluation ke liye
from sklearn.datasets import fetch_california_housing  # dataset load karne ke liye

# ==============================================================================
# 2. DATA COLLECTION & PREPROCESSING
# ==============================================================================
# Dataset load kar rahe hain
house_price_dataset = fetch_california_housing()

# Dataset ko pandas dataframe me convert kar rahe hain
df = pd.DataFrame(house_price_dataset.data, columns=house_price_dataset.feature_names)

# Target column (price) add kar rahe hain
df['price'] = house_price_dataset.target

# Data ka basic structure check kar rahe hain
print("Dataset Shape:", df.shape)

# First 5 rows dekh rahe hain
print("\nFirst 5 Rows:")
print(df.head())

# Missing values check kar rahe hain
print("\nMissing Values Count:")
print(df.isnull().sum())

# Data ki statistics (mean, min, max etc.) dekh rahe hain
print("\nStatistical Description:")
print(df.describe())

# ==============================================================================
# 3. DATA CORRELATION ANALYSIS
# ==============================================================================
# Features ke beech relation (correlation) check kar rahe hain
correlation = df.corr()

# Price ke saath kis feature ka kitna relation hai
print("\nCorrelation with Price:")
print(correlation['price'])

# Heatmap bana ke correlation visualize kar rahe hain
plt.figure(figsize=(10, 10))
sns.heatmap(correlation, cbar=True, square=True, fmt='.1f',
            annot=True, annot_kws={'size': 8}, cmap='Blues')

plt.title("Feature Correlation Heatmap")
plt.show()  # graph show karne ke liye

# ==============================================================================
# 4. SPLITTING THE DATA AND TARGET
# ==============================================================================
# Features (X) aur target (Y) alag kar rahe hain
X = df.drop(['price'], axis=1)
Y = df['price']

# Train aur Test data me split (80% train, 20% test)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

print("\nData Split Shapes (Total, Train, Test):")
print(X.shape, X_train.shape, X_test.shape)

# ==============================================================================
# 5. MODEL TRAINING (XGBoost)
# ==============================================================================
# Model bana rahe hain
model = XGBRegressor()

# Model train kar rahe hain
model.fit(X_train, Y_train)

# ==============================================================================
# 6. EVALUATION ON TRAINING DATA
# ==============================================================================
print("\n--- EVALUATION ON TRAINING DATA ---")

# Training data pe prediction
training_data_prediction = model.predict(X_train)

# R2 score (accuracy jaisa) aur MAE (error) calculate kar rahe hain
score_1 = metrics.r2_score(Y_train, training_data_prediction)
score_2 = metrics.mean_absolute_error(Y_train, training_data_prediction)

print("R squared error : ", score_1)
print('Mean Absolute Error : ', score_2)

# Actual vs Predicted graph (train data)
plt.scatter(Y_train, training_data_prediction)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual Price vs Predicted Price (Train Data)")
plt.show()

# ==============================================================================
# 7. EVALUATION ON TEST DATA
# ==============================================================================
print("\n--- EVALUATION ON TEST DATA ---")

# Test data pe prediction
test_data_prediction = model.predict(X_test)

# Test data ke liye bhi R2 aur MAE
test_score_1 = metrics.r2_score(Y_test, test_data_prediction)
test_score_2 = metrics.mean_absolute_error(Y_test, test_data_prediction)

print("R squared error : ", test_score_1)
print('Mean Absolute Error : ', test_score_2)
