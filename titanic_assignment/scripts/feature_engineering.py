import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def engineer_features(input_path, output_path):
    print(f"Loading cleaned data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # 1. Create Derived Features
    print("Creating derived features...")
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Title extraction
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    # Group rare titles
    rare_titles = ['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']
    df['Title'] = df['Title'].replace(rare_titles, 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    # Deck extraction
    df['Deck'] = df['Cabin'].apply(lambda x: x[0] if pd.notna(x) else 'U') # 'U' for Unknown
    
    # Age groups
    bins = [0, 12, 19, 59, 100]
    labels = ['Child', 'Teen', 'Adult', 'Senior']
    df['AgeGroup'] = pd.cut(df['Age'], bins=bins, labels=labels)
    
    # Fare per person
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    
    # 2. Categorical Encoding
    print("Encoding categorical features...")
    # One-hot encode nominal features
    nominal_cols = ['Sex', 'Embarked', 'Title', 'Deck', 'AgeGroup']
    df = pd.get_dummies(df, columns=nominal_cols, drop_first=True)
    
    # Pclass is already numeric and ordinal (1, 2, 3), but we can leave it as is or one-hot it if we want.
    # Usually, keeping it numeric is fine for ordinality.
    
    # 3. Feature Transformations
    print("Applying transformations...")
    # Log transform Fare (add small constant to avoid log(0))
    df['Fare_Log'] = np.log1p(df['Fare'])
    df['Age_Log'] = np.log1p(df['Age'])
    
    # 4. Scaling
    scaler = StandardScaler()
    numeric_cols = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize', 'FarePerPerson', 'Fare_Log', 'Age_Log']
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    
    # Drop columns that are no longer needed
    cols_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)
    
    # Save engineered data
    df.to_csv(output_path, index=False)
    print(f"Engineered data saved to {output_path}")
    return df

if __name__ == "__main__":
    input_path = os.path.join('titanic_assignment', 'data', 'train_cleaned.csv')
    output_path = os.path.join('titanic_assignment', 'data', 'train_engineered.csv')
    engineer_features(input_path, output_path)
