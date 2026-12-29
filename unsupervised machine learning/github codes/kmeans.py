import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples


data = pd.DataFrame({
    "Study_Hours": [2, 4, 5, 1, 7, 3, 6, 8, 2, 5, 9, 4, 6, 3, 7],
    "Attendance": [60, 75, 80, 50, 95, 70, 85, 98, 55, 82, 99, 72, 90, 65, 93],
    "Previous_Score": [55, 65, 72, 45, 90, 60, 80, 95, 50, 75, 98, 62, 85, 58, 88]
})

scaler = StandardScaler()

X_scaled = scaler.fit_transform(data)
wcss = []

for k in range(1, 11):

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    model.fit(X_scaled)

    wcss.append(model.inertia_)

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    wcss,
    marker='o'
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS / Inertia")
plt.title("Elbow Method")

plt.xticks(range(1, 11))
plt.grid()
plt.show()

silhouette_scores = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)

    silhouette_scores.append(score)

    print(f"K={k}, Silhouette Score={score:.4f}")


# Plot Silhouette Scores

plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 11),
    silhouette_scores,
    marker='o'
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score Comparison")

plt.xticks(range(2, 11))
plt.grid()
plt.show()



best_k = 3

final_model = KMeans(
    n_clusters=best_k,
    n_init=10,
    random_state=42
)

labels = final_model.fit_predict(X_scaled)

data['Cluster'] = labels

print("\nFinal WCSS:", final_model.inertia_)

print("\nCluster Centers:")
print(final_model.cluster_centers_)

print("\nCluster Counts:")
print(data['Cluster'].value_counts().sort_index())

score = silhouette_score(X_scaled, labels)

print("\nOverall Silhouette Score:", score)


samples = silhouette_samples(X_scaled, labels)

data['Silhouette_Sample'] = samples

print("\nIndividual Silhouette Samples:")
print(data[['Cluster', 'Silhouette_Sample']])


print("\nAverage Score Per Cluster:")

print(
    data.groupby('Cluster')['Silhouette_Sample'].mean()
)

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=data,
    x='Study_Hours',
    y='Previous_Score',
    hue='Cluster',
    palette='viridis',
    s=100
)

plt.title("Student Performance Clusters")
plt.grid()
plt.show()

data.to_csv("student_clustering_results.csv", index=False)

print("\nResults saved successfully!")
