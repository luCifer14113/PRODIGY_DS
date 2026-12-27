import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 1. LOAD DATA
df = pd.read_csv(r"D:\LUBDUB\PRODIGY_DS\Titanic-Dataset.csv")
df.columns = df.columns.str.strip().str.lower()

print("--- INITIAL DATA OVERVIEW ---")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("\nFirst 5 rows:\n", df.head())
print("\nMissing values check:\n", df.isnull().sum())

# 2. DATA CLEANING (NO MISSING VALUES)
df_clean = df.copy()

# FIX: Do NOT drop 'survived', 'pclass', or 'embarked' (needed for plots)
cols_to_drop = ['passengerid', 'name', 'ticket', 'cabin']
df_clean.drop(columns=cols_to_drop, errors='ignore', inplace=True)

before_rows = len(df_clean)
df_clean.drop_duplicates(inplace=True)
print(f"\nRemoved {before_rows - len(df_clean)} duplicate rows.")

# Fix invalid ages (<= 0)
if 'age' in df_clean.columns:
    invalid_age = df_clean['age'] <= 0
    if invalid_age.any():
        df_clean.loc[invalid_age, 'age'] = np.nan
        df_clean['age'] = df_clean['age'].fillna(df_clean['age'].median())

# Fix negative fares
if 'fare' in df_clean.columns:
    invalid_fare = df_clean['fare'] < 0
    if invalid_fare.any():
        df_clean.loc[invalid_fare, 'fare'] = df_clean['fare'].median()

# Ensure integer types
for col in ['survived', 'pclass', 'sibsp', 'parch']:
    if col in df_clean.columns:
        df_clean[col] = df_clean[col].astype(int)

# Feature Engineering
if 'sibsp' in df_clean.columns and 'parch' in df_clean.columns:
    df_clean['family_size'] = df_clean['sibsp'] + df_clean['parch'] + 1
    df_clean['is_alone'] = np.where(df_clean['family_size'] == 1, 'Yes', 'No')

if 'age' in df_clean.columns:
    df_clean['age_group'] = pd.cut(
        df_clean['age'],
        bins=[0, 12, 18, 35, 60, 100],
        labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']
    )

print("\n--- AFTER CLEANING ---")
print("Shape:", df_clean.shape)
print("\nSummary Statistics:\n", df_clean.describe())

# ==========================================
# 3. EXPLORATORY DATA ANALYSIS (EDA) & PLOTS
# ==========================================

# ------------------------------------------
# PLOT 1: HISTPLOT
# ------------------------------------------
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.histplot(data=df_clean, x='age', bins=30, kde=True, color='steelblue')
plt.title('Histplot: Distribution of Passenger Age')
plt.xlabel('Age')
plt.ylabel('Count')

plt.subplot(1, 2, 2)
sns.histplot(data=df_clean, x='fare', bins=30, kde=True, color='seagreen')
plt.title('Histplot: Distribution of Ticket Fare')
plt.xlabel('Fare')
plt.ylabel('Count')

plt.tight_layout()
plt.show()

# ------------------------------------------
# PLOT 2: BARPLOT
# ------------------------------------------
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
sns.barplot(data=df_clean, x='sex', y='survived', hue='pclass')
plt.title('Barplot: Survival Rate by Sex and Passenger Class')
plt.ylabel('Survival Rate')
plt.xlabel('Sex')

plt.subplot(1, 2, 2)
if 'embarked' in df_clean.columns:
    sns.barplot(data=df_clean, x='embarked', y='survived', hue='age_group')
    plt.title('Barplot: Survival Rate by Embarked Port & Age Group')
    plt.xlabel('Embarked Port')
else:
    sns.barplot(data=df_clean, x='pclass', y='survived', hue='age_group')
    plt.title('Barplot: Survival Rate by Class & Age Group')
    plt.xlabel('Passenger Class')
plt.ylabel('Survival Rate')

plt.tight_layout()
plt.show()

# ------------------------------------------
# PLOT 3: BOXPLOT
# ------------------------------------------
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
sns.boxplot(data=df_clean, x='pclass', y='fare', hue='survived')
plt.title('Boxplot: Fare Distribution by Class & Survival')
plt.xlabel('Passenger Class')
plt.ylabel('Fare')

plt.subplot(1, 2, 2)
sns.boxplot(data=df_clean, x='sex', y='age', hue='survived')
plt.title('Boxplot: Age Distribution by Sex & Survival')
plt.xlabel('Sex')
plt.ylabel('Age')

plt.tight_layout()
plt.show()

# ------------------------------------------
# PLOT 4: SCATTERPLOT
# ------------------------------------------
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df_clean, x='age', y='fare', hue='survived',
    style='pclass', size='family_size', alpha=0.8, palette='viridis'
)
plt.title('Scatterplot: Age vs Fare (Colored by Survival, Styled by Class)')
plt.xlabel('Age')
plt.ylabel('Fare')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# ------------------------------------------
# PLOT 5: HEATMAP
# ------------------------------------------
plt.figure(figsize=(9, 7))

numeric_cols = df_clean.select_dtypes(include=[np.number])
corr_matrix = numeric_cols.corr()

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, vmin=-1, vmax=1)
plt.title('Heatmap: Correlation Matrix of Numeric Variables')
plt.tight_layout()
plt.show()

# ==========================================
# 4. PRINT IDENTIFIED PATTERNS & TRENDS
# ==========================================
print("\n--- KEY PATTERNS & TRENDS IDENTIFIED ---")
if 'survived' in df_clean.columns:
    print(f"1. Overall Survival Rate: {df_clean['survived'].mean()*100:.2f}%")
if 'sex' in df_clean.columns and 'survived' in df_clean.columns:
    print(f"2. Female Survival Rate: {df_clean[df_clean['sex']=='female']['survived'].mean()*100:.2f}% vs Male: {df_clean[df_clean['sex']=='male']['survived'].mean()*100:.2f}%")
if 'pclass' in df_clean.columns and 'survived' in df_clean.columns:
    print(f"3. 1st Class Survival Rate: {df_clean[df_clean['pclass']==1]['survived'].mean()*100:.2f}% vs 3rd Class: {df_clean[df_clean['pclass']==3]['survived'].mean()*100:.2f}%")
if 'fare' in df_clean.columns and 'survived' in df_clean.columns:
    print(f"4. Average Fare of Survivors: ${df_clean[df_clean['survived']==1]['fare'].mean():.2f} vs Non-Survivors: ${df_clean[df_clean['survived']==0]['fare'].mean():.2f}")
if 'survived' in corr_matrix.columns:
    top_corr = corr_matrix['survived'].drop('survived').abs().idxmax()
    print(f"5. Highest correlation with survival: {top_corr} (r = {corr_matrix['survived'].drop('survived').abs().max():.2f})")