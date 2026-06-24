import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_excel("dataset/online_retail.xlsx")

# Create screenshots folder if needed
import os
os.makedirs("screenshots", exist_ok=True)

# Histogram
plt.figure(figsize=(8,5))
df["Quantity"].hist(bins=50)
plt.title("Quantity Distribution")
plt.xlabel("Quantity")
plt.ylabel("Frequency")
plt.savefig("screenshots/quantity_histogram.png")
plt.show()

# Boxplot
plt.figure(figsize=(8,5))
sns.boxplot(x=df["UnitPrice"])
plt.title("Unit Price Boxplot")
plt.savefig("screenshots/unitprice_boxplot.png")
plt.show()

# Top 10 Countries
plt.figure(figsize=(10,5))
df["Country"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Countries")
plt.savefig("screenshots/top_countries.png")
plt.show()

# Correlation Heatmap
numeric_df = df.select_dtypes(include=["int64","float64"])

plt.figure(figsize=(8,5))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("screenshots/heatmap.png")
plt.show()