import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer

# Sample dataset for demonstration
data = {
    'Feature_A': [10, 20, np.nan, 40, 50],
    'Category_X': ['Type_1', 'Type_2', 'Type_1', np.nan, 'Type_2'],
    'Feature_B': [1.5, np.nan, 2.5, 3.5, np.nan],
    'Status': ['Active', 'Pending', 'Active', 'Active', np.nan]
}

df = pd.DataFrame(data)
print("Initial Data:\n", df, "\n")

# --- Task 1 & 2: Encoding and Re-inserting at Original Position ---

def process_encoding(df, target_column):
    if target_column not in df.columns:
        return df
    
    # Store the original index of the column
    col_idx = df.columns.get_loc(target_column)
    
    # Perform One-Hot Encoding
    encoded_df = pd.get_dummies(df[target_column], prefix=target_column)
    
    # Remove the old column
    df = df.drop(columns=[target_column])
    
    # Insert new columns back into the original position
    for i, new_col in enumerate(encoded_df.columns):
        df.insert(col_idx + i, new_col, encoded_df[new_col])
    
    return df

# Applying to 'Category_X'
df = process_encoding(df, 'Category_X')

# --- Task 3: Missing Values Analysis ---

missing_counts = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df)) * 100

analysis = pd.DataFrame({
    'Missing Count': missing_counts,
    'Percentage (%)': missing_percent
})

print("Missing Value Analysis:\n", analysis, "\n")

# --- Task 4: Dynamic Imputation Based on Percentages ---

for col in df.columns:
    null_ratio = df[col].isnull().mean() * 100
    
    if null_ratio > 0:
        # Case A: Low missing values (< 10%) -> Simple Median Imputation
        if null_ratio < 10:
            imp = SimpleImputer(strategy='median')
            df[[col]] = imp.fit_transform(df[[col]])
            print(f"Applied Median Imputation to {col}")
            
        # Case B: Moderate missing values (10% - 30%) -> KNN Imputation
        elif 10 <= null_ratio <= 30:
            # KNN works only on numeric data; otherwise use Most Frequent
            if df[col].dtype == 'object':
                imp = SimpleImputer(strategy='most_frequent')
            else:
                imp = KNNImputer(n_neighbors=2)
            
            df[[col]] = imp.fit_transform(df[[col]])
            print(f"Applied KNN/Frequent Imputation to {col}")
            
        # Case C: High missing values (> 30%) -> Marked as 'Missing' or special value
        else:
            print(f"Warning: {col} has high missing rate ({null_ratio}%). Review manually.")

print("\nFinal Processed Data:\n", df)
