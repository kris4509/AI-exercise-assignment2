# Titanic Dataset Analysis

This project is an AI assignment focused on building a predictive model for Titanic survival. It involves data cleaning, feature engineering, and feature selection.

## Project Structure
titanic_assignment/
│
├── data/
│ ├── train.csv
│ └── test.csv
│
├── notebooks/
│ └── Titanic_Feature_Engineering.ipynb
│
├── scripts/
│ ├── data_cleaning.py
│ ├── feature_engineering.py
│ └── feature_selection.py
│
├── README.md
└── requirements.txt

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run data cleaning:
   ```bash
   python scripts/data_cleaning.py
   ```
3. Run feature engineering:
   ```bash
   python scripts/feature_engineering.py
   ```
4. Run feature selection:
   ```bash
   python scripts/feature_selection.py
   ```
5. Explore the notebook:
   `notebooks/Titanic_Feature_Engineering.ipynb`

## Approach
- **Data Cleaning**: Handled missing values, outliers, and inconsistencies.
- **Feature Engineering**: Created derived features like `FamilySize`, `IsAlone`, `Title`, and `Deck`.
- **Feature Selection**: Analyzed correlations and used Random Forest to rank feature importance.

## Key Findings
- **Gender & Titles**: Gender is the strongest predictor of survival. Passengers with titles like 'Mr' had significantly lower survival rates compared to 'Miss' or 'Mrs'.
- **Socio-economic Status**: `Pclass` (Class) and `Fare` showed strong correlations with survival, indicating that higher-class passengers had a better chance of surviving.
- **Feature Engineering**: 
    - `Title` extraction proved very useful as it captures both gender and social status.
    - `FamilySize` and `IsAlone` helped identify that traveling with a small family increased survival chances compared to traveling alone or with a very large family.
    - Log transformations on `Fare` and `Age` helped normalize their distributions for better model performance.
- **Feature Importance**: Random Forest ranking identified `Fare`, `Sex`, and `Age` as the most influential features.
