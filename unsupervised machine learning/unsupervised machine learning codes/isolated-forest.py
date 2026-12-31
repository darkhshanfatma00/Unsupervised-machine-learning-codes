import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest

# Dataset (includes an unusual observation)
data = pd.DataFrame({
    "Study_Hours": [2, 4, 5, 1, 7, 3, 6, 8, 2, 5, 25],
    "Attendance": [60, 75, 80, 50, 90, 65, 85, 95, 55, 78, 10]
})

# Isolation Forest
model = IsolationForest(
    contamination=0.1,
    random_state=42
)

# Predictions
data["Anomaly"] = model.fit_predict(data)

# Anomaly Scores
data["Anomaly_Score"] = model.decision_function(
    data[["Study_Hours", "Attendance"]]
)

# Display Results
print(data)

print("\nAnomalies:")
print(data[data["Anomaly"] == -1])

print("\nNormal Observations:")
print(data[data["Anomaly"] == 1])

# Visualization
sns.scatterplot(
    data=data,
    x="Study_Hours",
    y="Attendance",
    hue="Anomaly",
    palette={1: "blue", -1: "red"},
    s=120
)

plt.title("Isolation Forest - Anomaly Detection")
plt.show()

# Anomaly Score Visualization
plt.figure(figsize=(10, 5))

sns.barplot(
    data=data,
    x=data.index,
    y="Anomaly_Score"
)

plt.axhline(0, linestyle="--")
plt.xlabel("Data Point")
plt.ylabel("Anomaly Score")
plt.title("Isolation Forest Anomaly Scores")
plt.show()