import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# 1. Generate synthetic data
X, y = make_blobs(
    n_samples=300,
    centers=3,
    n_features=2,
    cluster_std=1.0,
    random_state=42
)

# 2. Plot original data
plt.scatter(X[:, 0], X[:, 1])
plt.title("Original Data")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# 3. Apply KMeans
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans.fit(X)

# 4. Get results
labels = kmeans.labels_
centroids = kmeans.cluster_centers_

# 5. Plot clustered data
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap='viridis'
)

# Plot centroids
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker='X',
    s=200,
    color='red',
    label='Centroids'
)

plt.title("K-Means Clustering")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()

# 6. Print results
print("Centroids:")
print(centroids)

print("Inertia:", kmeans.inertia_)