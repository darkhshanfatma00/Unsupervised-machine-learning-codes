import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# Dataset
data = pd.DataFrame({
    "Study_Hours": [2, 4, 5, 1, 7, 3, 6, 8, 2, 5, 9, 4, 6, 3, 7],
    "Attendance": [60, 75, 80, 50, 90, 65, 85, 95, 55, 78, 98, 70, 88, 62, 92]
})

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# DBSCAN
model = DBSCAN(eps=0.8, min_samples=2)
data["Cluster"] = model.fit_predict(X_scaled)

# Evaluation
print(data)
print("Cluster Labels:", model.labels_)

# Silhouette Score (only when at least 2 clusters exist)
valid_labels = set(model.labels_) - {-1}

if len(valid_labels) >= 2:
    mask = model.labels_ != -1
    score = silhouette_score(
        X_scaled[mask],
        model.labels_[mask]
    )
    print("Silhouette Score:", score)
else:
    print("Silhouette Score cannot be calculated.")

# Visualization
sns.scatterplot(
    data=data,
    x="Study_Hours",
    y="Attendance",
    hue="Cluster",
    palette="viridis",
    s=100
)

plt.title("DBSCAN Clustering")
plt.show()