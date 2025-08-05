import pandas as pd

# Load the dataset with semicolon as the delimiter
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(url, sep=';')

# Preview the dataset
print(df.head())
# Count of wines for each quality rating
quality_counts = df['quality'].value_counts().sort_index()
print("Wine count by quality:\n", quality_counts)

# Percentage of wines in each quality category
quality_percentage = (quality_counts / len(df)) * 100
print("\nPercentage of wines by quality:\n", quality_percentage.round(2))
# Correlation matrix
correlation_matrix = df.corr(numeric_only=True)
print("\nCorrelation matrix:\n", correlation_matrix)

# Feature with highest positive correlation with 'quality'
quality_corr = correlation_matrix['quality'].drop('quality')
top_corr_feature = quality_corr.idxmax()
top_corr_value = quality_corr.max()
print(f"\nFeature most positively correlated with quality: {top_corr_feature} ({top_corr_value:.2f})")
# New binary column: is_high_quality
df['is_high_quality'] = df['quality'] >= 7

# Check value counts
print("\nHigh quality wine count:\n", df['is_high_quality'].value_counts())