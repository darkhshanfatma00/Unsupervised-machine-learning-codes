from sklearn.cluster import KMeans
import numpy as np
import pandas as pd 
from sklearn.preprocessing import StandardScaler

data = pd.DataFrame({
    "Study_Hours": [2, 4, 5, 1, 7, 3, 6, 8, 2, 5, 9, 4, 6, 3, 7],
    "Attendance": [60, 75, 80, 50, 95, 70, 85, 98, 55, 82, 99, 72, 90, 65, 93],
    "Previous_Score": [55, 65, 72, 45, 90, 60, 80, 95, 50, 75, 98, 62, 85, 58, 88]
})
X=data[["Study_Hours","Attendance","Previous_Score"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

def divisive_clustering(X, depth=2):

    clusters = [np.arange(len(X))]

    for _ in range(depth):

        new_clusters = []

        for indices in clusters:

            if len(indices) < 2:
                new_clusters.append(indices)
                continue

            model = KMeans(
                n_clusters=2,
                n_init=10,
                random_state=42
            )

            labels = model.fit_predict(X[indices])

            for label in [0, 1]:

                new_indices = indices[labels == label]

                if len(new_indices) > 0:
                    new_clusters.append(new_indices)

        clusters = new_clusters

    final_labels = np.full(len(X), -1)

    for cluster_id, indices in enumerate(clusters):
        final_labels[indices] = cluster_id

    return final_labels


labels_divisive = divisive_clustering(X_scaled, depth=2)

print("Labels:", labels_divisive)
print("Number of clusters:", len(np.unique(labels_divisive)))