from sklearn.cluster import DBSCAN
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

data = pd.DataFrame({
    "Study_Hours": [2, 4, 5, 1, 7, 3, 6, 8, 2, 5, 9, 4, 6, 3, 7],
    "Attendance": [60, 75, 80, 50, 95, 70, 85, 98, 55, 82, 99, 72, 90, 65, 93],
    "Previous_Score": [55, 65, 72, 45, 90, 60, 80, 95, 50, 75, 98, 62, 85, 58, 88]
})
X=data[["Study_Hours","Attendance","Previous_Score"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


model = DBSCAN(
    eps=0.5,
    min_samples=5,
    metric='euclidean'
)

labels_dbscan = model.fit_predict(X_scaled)

print("Labels:", labels_dbscan)

n_clusters = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)

n_noise = np.sum(labels_dbscan == -1)

print("Number of clusters:", n_clusters)
print("Number of noise points:", n_noise)