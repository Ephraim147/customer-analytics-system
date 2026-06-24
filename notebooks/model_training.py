import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
import os

os.makedirs("models", exist_ok=True)
os.makedirs("screenshots", exist_ok=True)

# Load scaled RFM data
scaled_df = pd.read_csv("dataset/scaled_rfm.csv")
rfm = pd.read_csv("dataset/rfm_data.csv")

# Elbow Method
wcss = []

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(scaled_df)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(2, 11), wcss, marker="o")
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.savefig("screenshots/elbow_method.png")
plt.show()

# Final Model
final_kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = final_kmeans.fit_predict(scaled_df)

# Add cluster column
rfm["Cluster"] = clusters

# Save clustered data
rfm.to_csv("dataset/customer_segments.csv", index=False)

# Save model
joblib.dump(final_kmeans, "models/kmeans_model.pkl")

# Evaluation
score = silhouette_score(scaled_df, clusters)

print("K-Means Model Training Completed!")
print("Number of Clusters: 4")
print("Silhouette Score:", score)
print("Customer segments saved successfully!")