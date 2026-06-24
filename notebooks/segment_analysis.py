import pandas as pd

df = pd.read_csv("dataset/customer_segments.csv")

print("Customers per Cluster")
print(df["Cluster"].value_counts())

print("\nAverage Values by Cluster")
print(df.groupby("Cluster")[["Recency","Frequency","Monetary"]].mean())