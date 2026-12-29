from sklearn.cluster import AgglomerativeClustering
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


model = AgglomerativeClustering(
    n_clusters=3,
    metric='euclidean',
    linkage='ward'
)

labels_agglomerative = model.fit_predict(X_scaled)

print("Labels:", labels_agglomerative)