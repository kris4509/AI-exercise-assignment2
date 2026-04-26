import pandas as pd
import numpy as np
import os

def clean_data(input_path, output_path):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # 1. Missing Value Handling
    print("Handling missing values...")
    # Age: Impute with median
    df['Age'] = df['Age'].fillna(df['Age'].median())
    
    # Embarked: Impute with mode
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    
    # Cabin: Create indicator and drop original
    df['HasCabin'] = df['Cabin'].apply(lambda x: 0 if pd.isna(x) else 1)
    # Note: We keep Cabin for now because feature engineering might need it for Deck extraction
    # But for cleaning purposes, we've handled the missingness.
    
    # 2. Outlier Handling (Fare and Age)
    print("Handling outliers...")
    # For Fare, we can cap at 99th percentile or use log transform later
    # Here we'll cap Fare and Age at 3 standard deviations or use IQR
    def cap_outliers(series):
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return series.clip(lower_bound, upper_bound)

    df['Fare'] = cap_outliers(df['Fare'])
    # Age doesn't typically have extreme outliers that are "wrong", but we'll leave it for now or cap if needed.
    
    # 3. Data Consistency
    print("Ensuring data consistency...")
    df['Sex'] = df['Sex'].str.lower().str.strip()
    
    # 4. Remove Duplicates
    initial_count = len(df)
    df.drop_duplicates(inplace=True)
    if len(df) < initial_count:
        print(f"Removed {initial_count - len(df)} duplicate rows.")
    
    # Save cleaned data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path}")
    return df

if __name__ == "__main__":
    train_path = os.path.join('titanic_assignment', 'data', 'train.csv')
    output_path = os.path.join('titanic_assignment', 'data', 'train_cleaned.csv')
    clean_data(train_path, output_path)
