import pandas as pd
import joblib

# Load model and test data
model = joblib.load('house_price_model.pkl')
test_data = pd.read_csv('data/test.csv')

# Prepare data (drop 'Id' to match training data structure)
ids = test_data['Id']
X_test = test_data.drop(['Id'], axis=1)

# Generate predictions
predictions = model.predict(X_test)

# Save submission file for Kaggle
output = pd.DataFrame({'Id': ids, 'SalePrice': predictions})
output.to_csv('data/submission.csv', index=False)

print("✅ DONE! File 'submission.csv' created in the data folder.")