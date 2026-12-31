import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# Dataset
data = pd.DataFrame({
    "Study_Hours": [2, 4, 5, 1, 7, 3, 6, 8, 2, 5, 9, 4, 6, 3, 7],
    "Attendance": [60, 75, 80, 50, 90, 65, 85, 95, 55, 78, 98, 70, 88, 62, 92]
})

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# Dendrogram
linkage_matrix = linkage(X_scaled, method="ward")

plt.figure(figsize=(10, 5))
dendrogram(linkage_matrix)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()

# Agglomerative Clustering
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

data["Cluster"] = model.fit_predict(X_scaled)

# Evaluation
print(data)
print("Silhouette Score:", silhouette_score(X_scaled, data["Cluster"]))

# Visualization
sns.scatterplot(
    data=data,
    x="Study_Hours",
    y="Attendance",
    hue="Cluster",
    palette="viridis",
    s=100
)

plt.title("Agglomerative Clustering")
plt.show()