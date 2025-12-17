import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# 1. LOAD DATA
print("📂 Loading data...")
data = pd.read_csv('data/train.csv')

# 2. SEPARATE FEATURES (X) AND TARGET (y)
# We drop 'SalePrice' because it's what we want to predict
# We drop 'Id' because it's just a number, not a house feature
X = data.drop(['SalePrice', 'Id'], axis=1)
y = data['SalePrice']

# 3. IDENTIFY COLUMN TYPES
# We need to treat numbers and text differently
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X.select_dtypes(include=['object']).columns

# 4. DEFINE PREPROCESSING STEPS (The "Cleaning Crew")

# Strategy for Numerical Data: Fill missing values with the Median
numerical_transformer = SimpleImputer(strategy='median')

# Strategy for Categorical Data:
# - Fill missing values with 'missing' (e.g., No Pool)
# - Convert text to numbers using OneHotEncoder
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Combine both strategies
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# 5. DEFINE THE MODEL PIPELINE
# The pipeline does: Preprocessing -> Training (Random Forest)
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# 6. SPLIT DATA (Train / Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. TRAIN THE MODEL
print("⏳ Training model... this might take a moment.")
model.fit(X_train, y_train)

# 8. EVALUATE
print("✅ Model trained!")
predictions = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print(f"\n--- 📊 RESULTS ---")
print(f"📉 Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print("This means our predictions are off by this amount on average.")