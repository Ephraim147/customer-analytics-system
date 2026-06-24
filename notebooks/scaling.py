import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

# Load RFM data
rfm = pd.read_csv("dataset/rfm_data.csv")

# Remove CustomerID column
X = rfm[["Recency", "Frequency", "Monetary"]]

# Scaling
scaler = StandardScaler()
scaled_data = scaler.fit_transform(X)

# Save scaled dataset
scaled_df = pd.DataFrame(
    scaled_data,
    columns=["Recency", "Frequency", "Monetary"]
)

scaled_df.to_csv("dataset/scaled_rfm.csv", index=False)

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

print("Scaling completed successfully!")
print("Shape:", scaled_df.shape)