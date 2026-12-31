import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Dataset
data = pd.DataFrame({
    "Study_Hours": [2, 4, 5, 1, 7, 3, 6, 8, 2, 5, 9, 4, 6, 3, 7],
    "Attendance": [60, 75, 80, 50, 90, 65, 85, 95, 55, 78, 98, 70, 88, 62, 92]
})

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# Elbow Method
inertia = []

for k in range(1, 10):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    model.fit(X_scaled)
    inertia.append(model.inertia_)

plt.plot(range(1, 10), inertia, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# Train K-Means
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
data["Cluster"] = kmeans.fit_predict(X_scaled)

# Evaluation
print("Inertia:", kmeans.inertia_)
print("Silhouette Score:", silhouette_score(X_scaled, data["Cluster"]))
print(data)

# Visualization
sns.scatterplot(
    data=data,
    x="Study_Hours",
    y="Attendance",
    hue="Cluster",
    palette="viridis",
    s=100
)

plt.title("K-Means Clustering")
plt.show()