import pandas as pd

# Load dataset
df = pd.read_excel("dataset/online_retail.xlsx")

print("Original Shape:", df.shape)

# Remove missing CustomerID
df = df.dropna(subset=["CustomerID"])

# Remove duplicates
df = df.drop_duplicates()

# Remove negative Quantity
df = df[df["Quantity"] > 0]

# Remove negative UnitPrice
df = df[df["UnitPrice"] > 0]

print("Cleaned Shape:", df.shape)

# Save cleaned dataset
df.to_csv("dataset/cleaned_online_retail.csv", index=False)

print("Dataset cleaned and saved successfully!")