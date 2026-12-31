import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Dataset
data = pd.DataFrame({
    "Study_Hours": [2, 4, 5, 1, 7, 3, 6, 8, 2, 5],
    "Attendance": [60, 75, 80, 50, 90, 65, 85, 95, 55, 78],
    "Assignment_Score": [50, 65, 70, 40, 90, 55, 80, 95, 45, 72],
    "Sleep_Hours": [5, 6, 7, 4, 8, 5, 7, 8, 4, 6]
})

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# PCA
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Explained Variance
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nCumulative Explained Variance:")
print(pca.explained_variance_ratio_.cumsum())

print("\nTransformed Shape:")
print(X_pca.shape)

# Variance Plot
plt.figure(figsize=(8, 5))
sns.barplot(
    x=[f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
    y=pca.explained_variance_ratio_
)

plt.title("Explained Variance Ratio")
plt.xlabel("Principal Components")
plt.ylabel("Variance")
plt.show()

# Cumulative Variance Plot
plt.plot(
    range(1, len(pca.explained_variance_ratio_) + 1),
    pca.explained_variance_ratio_.cumsum(),
    marker="o"
)

plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance")
plt.grid()
plt.show()

# 2D PCA Visualization
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)

pca_data = pd.DataFrame(X_2d, columns=["PC1", "PC2"])

sns.scatterplot(data=pca_data, x="PC1", y="PC2", s=100)
plt.title("PCA - Two Principal Components")
plt.show()