import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

def select_features(input_path, target_col='Survived'):
    print(f"Loading engineered data from {input_path}...")
    df = pd.read_csv(input_path)
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # 1. Correlation Analysis
    print("Performing correlation analysis...")
    corr_matrix = df.corr()
    # High correlation with target
    target_corr = corr_matrix[target_col].abs().sort_values(ascending=False)
    print("\nTop 10 correlated features with target:")
    print(target_corr.head(11)) # including Survived itself
    
    # 2. Feature Importance with Random Forest
    print("\nCalculating feature importance using Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop 10 features by Random Forest importance:")
    print(importances.head(10))
    
    # 3. Recursive Feature Elimination (RFE)
    print("\nPerforming Recursive Feature Elimination (RFE)...")
    rfe = RFE(estimator=rf, n_features_to_select=10)
    rfe.fit(X, y)
    
    selected_rfe = X.columns[rfe.support_].tolist()
    print("\nFeatures selected by RFE:")
    print(selected_rfe)
    
    # Final Selection Recommendation
    # We'll take top features from RF and RFE
    final_features = list(set(importances.head(10).index.tolist() + selected_rfe))
    print("\nFinal recommended features for model:")
    print(final_features)
    
    # Optional: Save a plot of feature importance
    plt.figure(figsize=(10, 8))
    importances.head(15).plot(kind='barh')
    plt.title('Top 15 Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    # Create output dir if not exists
    os.makedirs('titanic_assignment/reports', exist_ok=True)
    plt.savefig('titanic_assignment/reports/feature_importance.png')
    print("Feature importance plot saved to titanic_assignment/reports/feature_importance.png")
    
    return final_features

if __name__ == "__main__":
    input_path = os.path.join('titanic_assignment', 'data', 'train_engineered.csv')
    select_features(input_path)
