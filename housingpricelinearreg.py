# Step 1: Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Import the data file (update filename if needed)
df = pd.read_csv("housing.csv")  # replace with actual filename

# Step 3: Display the contents (top and bottom 5 rows)
print("Top 5 rows:\n", df.head())
print("\nBottom 5 rows:\n", df.tail())

# Step 4: Display histograms of some numeric fields
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[numeric_cols].hist(bins=20, figsize=(15, 10))
plt.tight_layout()
plt.show()

# Step 5: Find out null values in the data
null_counts = df.isnull().sum()
print("\nNull values in each column:\n", null_counts)

# Optional: Drop or fill null values (e.g., fill numeric with median)
df_filled = df.fillna(df.median(numeric_only=True))

# Step 6: Find out which are the numeric fields
print("\nNumeric Fields:")
print(numeric_cols.tolist())

# Step 7: Analyze correlations between numeric features
correlation_matrix = df[numeric_cols].corr()
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Matrix of Numeric Features")
plt.show()

# Step 8: List categorical features
categorical_cols = df.select_dtypes(include='object').columns
print("\nCategorical Features:")
print(categorical_cols.tolist())

# Optional: Divide into nominal and ordinal if known
nominal_features = ['Neighborhood', 'HouseStyle']  # example
ordinal_features = ['OverallQual', 'ExterCond']    # example

print("\nNominal Features:", nominal_features)
print("Ordinal Features:", ordinal_features)

# Step 9: Convert ordinal features to nominal using One-Hot Encoding

# 1. Convert ordinal columns to string to treat them as nominal
df_filled[ordinal_features] = df_filled[ordinal_features].astype(str)

# 2. Apply One-Hot Encoding to ordinal features
df_encoded = pd.get_dummies(df_filled, columns=ordinal_features)

# 3. (Optional) Also encode nominal features if needed
df_encoded = pd.get_dummies(df_encoded, columns=nominal_features)

# Display the updated column names after encoding
print("\nData after One-Hot Encoding - Columns:\n", df_encoded.columns.tolist())