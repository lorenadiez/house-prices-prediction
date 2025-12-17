import pandas as pd
import numpy as np
import joblib  # <--- IMPORTANT: Needed to save the model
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
X = data.drop(['SalePrice', 'Id'], axis=1)
y = data['SalePrice']

# 3. IDENTIFY COLUMN TYPES
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X.select_dtypes(include=['object']).columns

# 4. DEFINE PREPROCESSING STEPS
# Numerical: Fill missing with median
numerical_transformer = SimpleImputer(strategy='median')

# Categorical: Fill missing with 'missing' & convert to numbers
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Bundle preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# 5. DEFINE THE MODEL PIPELINE
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# 6. SPLIT DATA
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

# 9. SAVE THE MODEL (Esta es la parte que te faltaba)
print("\n💾 Saving model to 'house_price_model.pkl'...")
joblib.dump(model, 'house_price_model.pkl')
print("✅ Model saved! Ready for deployment.")