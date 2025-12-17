import pandas as pd

# Load data
try:
    df = pd.read_csv('data/train.csv')
    print("✅ Data loaded successfully.")
except FileNotFoundError:
    print("❌ Error: 'data/train.csv' not found. Please check the directory.")
    exit()

print("\n--- 🏠 DATA OVERVIEW ---")
print(f"Dataset Shape (Rows, Columns): {df.shape}")

print("\n--- ⚠️ MISSING DATA (TOP 5) ---")
# Calculate missing values per column
missing = df.isnull().sum().sort_values(ascending=False).head(5)
print(missing[missing > 0])

print("\n--- 📋 SAMPLE HOUSE RECORD ---")
# View the first row transposed for better readability
print(df.iloc[0])