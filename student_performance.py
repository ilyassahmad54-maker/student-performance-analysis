import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# --- PHASE 1: SETUP & REAL DATA LOADING ---

try:
    df = pd.read_csv("student_data.csv")
    print("Real dataset loaded successfully!")
except FileNotFoundError:
    print("CSV file not found. Using sample data for demonstration.")
    data = {
        'Hours_Studied': [10, 15, 5, 20, 12, 18, 8, 14, 2, 25],
        'Sleep_Hours': [8, 7, 5, 6, 9, 7, 8, 6, 4, 7],
        'Stress_Level': [2, 5, 8, 4, 1, 6, 3, 5, 9, 2],
        'Final_Score': [85, 90, 60, 95, 88, 92, 78, 84, 45, 98]
    }
    df = pd.DataFrame(data)

# --- PHASE 2: DATA CLEANING ---

print("\n--- Missing Values Count ---")
print(df.isnull().sum())

if df['Final_Score'].isnull().any():
    df['Final_Score'] = df['Final_Score'].fillna(df['Final_Score'].median())

# --- PHASE 3: EXPLORATION (MULTI-PLOT LAYOUT) ---
# We create a large figure with a grid of 2 rows and 2 columns
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Student Performance Comprehensive Analysis', fontsize=20)

# 1. The Grade Spread (Top Left)
sns.histplot(df['Final_Score'], bins=10, kde=True, color='skyblue', ax=axes[0, 0])
axes[0, 0].set_title("Distribution of Final Scores")

# 2. Categorizing and Comparing (Top Right)
if 'Stress_Level' in df.columns:
    # Use 'observed=False' to avoid warnings with categorical data
    df['Stress_Category'] = pd.cut(df['Stress_Level'], bins=[0, 3, 6, 11], labels=['Low', 'Medium', 'High'])
    sns.barplot(data=df, x='Stress_Category', y='Final_Score', palette='coolwarm', ax=axes[0, 1])
    axes[0, 1].set_title("Average Score by Stress Level")

# 3. Relationship Discovery (Bottom Left)
sns.regplot(data=df, x='Hours_Studied', y='Final_Score', scatter_kws={'alpha':0.6}, line_kws={'color':'green'}, ax=axes[1, 0])
axes[1, 0].set_title("Impact of Study Hours on Score")

# 4. Correlation Heatmap (Bottom Right)
# We filter for numeric columns only to avoid errors with the Heatmap
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='YlGnBu', fmt='.2f', ax=axes[1, 1])
axes[1, 1].set_title("Correlation Matrix")

# Adjust layout so labels don't overlap
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# --- PHASE 4: SUMMARY ---
print("\n--- Project Insights ---")
correlation = df['Hours_Studied'].corr(df['Final_Score'])
print(f"1. Correlation between Study and Score: {correlation:.2f}")
print("2. The multi-plot window above shows the full story of the data.")
print("3. Check for Outliers: Look at the scatter plot for dots far from the green line.")