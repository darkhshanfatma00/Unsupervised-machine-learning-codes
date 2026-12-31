import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Dataset
data = pd.DataFrame({
    "Study_Hours": [2, 4, 5, 1, 7, 3, 6, 8, 2, 5, 9, 4, 6, 3, 7],
    "Attendance": [60, 75, 80, 50, 90, 65, 85, 95, 55, 78, 98, 70, 88, 62, 92]
})

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# Divisive clustering function
def divisive_clustering(X, n_clusters):
    clusters = [list(range(len(X)))]

    while len(clusters) < n_clusters:
        # Select the largest cluster
        largest_index = max(
            range(len(clusters)),
            key=lambda i: len(clusters[i])
        )

        current_cluster = clusters.pop(largest_index)

        if len(current_cluster) < 2:
            clusters.append(current_cluster)
            break

        # Split into two clusters
        model = KMeans(
            n_clusters=2,
            n_init=10,
            random_state=42
        )

        labels = model.fit_predict(X[current_cluster])

        cluster_1 = [
            current_cluster[i]
            for i in range(len(current_cluster))
            if labels[i] == 0
        ]

        cluster_2 = [
            current_cluster[i]
            for i in range(len(current_cluster))
            if labels[i] == 1
        ]

        clusters.extend([cluster_1, cluster_2])

    final_labels = [0] * len(X)

    for cluster_id, indices in enumerate(clusters):
        for index in indices:
            final_labels[index] = cluster_id

    return final_labels


# Apply Divisive Clustering
data["Cluster"] = divisive_clustering(X_scaled, 3)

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

plt.title("Divisive Hierarchical Clustering")
plt.show()