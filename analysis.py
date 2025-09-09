# 📌 Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ===============================
# Task 1: Load and Explore Dataset
# ===============================

try:
    # Load the Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame
    df['species'] = iris.target_names[iris.target]  # Add species names
    
    print("✅ Dataset loaded successfully!\n")
    
except FileNotFoundError:
    print("❌ File not found. Please check the dataset path.")
except Exception as e:
    print(f"⚠️ An error occurred: {e}")

# Display first few rows
print("First 5 rows of dataset:")
print(df.head(), "\n")

# Explore data structure
print("Dataset Info:")
print(df.info(), "\n")

# Check missing values
print("Missing values per column:")
print(df.isnull().sum(), "\n")

# Clean dataset (Iris has no missing values, but in general)
df = df.dropna()  # or df.fillna(df.mean()) if needed


# ===============================
# Task 2: Basic Data Analysis
# ===============================

# Compute statistics
print("📊 Descriptive Statistics:")
print(df.describe(), "\n")

# Grouping: mean of numerical columns by species
print("📊 Average measurements by species:")
grouped = df.groupby("species").mean()
print(grouped, "\n")

# Interesting finding
print("Insight: Setosa flowers generally have smaller sepal and petal sizes compared to Versicolor and Virginica.\n")


# ===============================
# Task 3: Data Visualization
# ===============================

sns.set(style="whitegrid")  # Better styling

# 1. Line Chart (example: petal length over index to mimic time series)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df['petal length (cm)'], label="Petal Length", color='purple')
plt.title("Line Chart - Petal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart (average petal length per species)
plt.figure(figsize=(8, 5))
sns.barplot(x="species", y="petal length (cm)", data=df, palette="Set2", estimator="mean")
plt.title("Bar Chart - Avg Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal length)
plt.figure(figsize=(8, 5))
sns.histplot(df['sepal length (cm)'], bins=20, kde=True, color="blue")
plt.title("Histogram - Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (sepal length vs petal length)
plt.figure(figsize=(8, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="deep")
plt.title("Scatter Plot - Sepal vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
