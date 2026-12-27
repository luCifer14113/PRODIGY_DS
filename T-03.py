import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Set visual style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ==========================================
# 1. LOAD DATASET
# ==========================================
# Change this path if needed
DATA_PATH = r"D:\LUBDUB\PRODIGY_DS\bank-full.csv"

df = pd.read_csv(DATA_PATH, sep=';')

print("--- DATASET OVERVIEW ---")
print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nColumn data types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum().sum())
print("\nTarget distribution (y):\n", df['y'].value_counts(normalize=True))

# ==========================================
# 2. DATA CLEANING & PREPROCESSING
# ==========================================
df_clean = df.copy()

# Standardize column names (lowercase, strip spaces)
df_clean.columns = df_clean.columns.str.strip().str.lower()

# Separate features and target
X = df_clean.drop('y', axis=1)
y = df_clean['y'].map({'yes': 1, 'no': 0})  # Encode target

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(exclude=['object']).columns.tolist()

print(f"\nCategorical columns ({len(categorical_cols)}):", categorical_cols)
print(f"Numerical columns ({len(numerical_cols)}):", numerical_cols)

# ==========================================
# 3. TRAIN-TEST SPLIT
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} rows")
print(f"Test set: {X_test.shape[0]} rows")

# ==========================================
# 4. PREPROCESSING PIPELINE (OneHotEncoding)
# ==========================================
# Decision trees in scikit-learn need numeric input.
# We one-hot encode categorical columns and pass numeric columns through.
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
        ('num', 'passthrough', numerical_cols)
    ]
)

# ==========================================
# 5. BUILD & TRAIN DECISION TREE CLASSIFIER
# ==========================================
# Using a Pipeline ensures the exact same preprocessing is applied to train & test data
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', DecisionTreeClassifier(
        criterion='gini',
        max_depth=8,            # Limits tree depth to prevent overfitting
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ))
])

model.fit(X_train, y_train)

# ==========================================
# 6. MODEL EVALUATION
# ==========================================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\n--- MODEL EVALUATION ---")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=['No', 'Yes']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted No', 'Predicted Yes'],
            yticklabels=['Actual No', 'Actual Yes'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.show()

# ==========================================
# 7. VISUALIZE THE DECISION TREE (Top 3 levels)
# ==========================================
plt.figure(figsize=(22, 12))
plot_tree(
    model.named_steps['classifier'],
    feature_names=model.named_steps['preprocessor'].get_feature_names_out(),
    class_names=['No', 'Yes'],
    filled=True,
    rounded=True,
    max_depth=3,          # Show only top 3 levels for readability
    fontsize=9
)
plt.title('Decision Tree Classifier (Top 3 Levels)')
plt.tight_layout()
plt.show()

# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================
# Get feature names after one-hot encoding
feature_names = model.named_steps['preprocessor'].get_feature_names_out()
importances = model.named_steps['classifier'].feature_importances_

# Create a DataFrame for top features
feat_imp = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False).head(15)

plt.figure(figsize=(10, 6))
sns.barplot(data=feat_imp, x='Importance', y='Feature', palette='viridis')
plt.title('Top 15 Feature Importances in Decision Tree')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()

print("\nTop 10 Most Important Features:\n")
print(feat_imp.head(10).to_string(index=False))