import pandas as pd

df = pd.read_csv("dataset/customer_segments.csv")

print("Cluster Distribution")
print(df["Cluster"].value_counts())

print("\nCluster Summary")
print(df.groupby("Cluster")[["Recency","Frequency","Monetary"]].mean())

print("\nModel Evaluation Complete")