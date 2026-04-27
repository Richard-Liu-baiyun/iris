import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Load the dataset
data = pd.read_csv('iris.data', header=None)
data.columns = ['SepalLength', 'SepalWidth', 'PetalLength', 'PetalWidth', 'Species']

# Extract features and labels
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Reduce dimensions for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# K-Means clustering
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42)
kmeans_labels = kmeans.fit_predict(X)

# GMM clustering
gmm = GaussianMixture(n_components=3, random_state=42)
gmm_labels = gmm.fit_predict(X)

# Visualize K-Means results
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels, cmap='viridis', s=50)
plt.title('K-Means Clustering')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')

# Visualize GMM results
plt.subplot(1, 2, 2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=gmm_labels, cmap='viridis', s=50)
plt.title('GMM Clustering')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.show()

# Evaluate clustering accuracy
def clustering_accuracy(true_labels, predicted_labels):
    # Map predicted labels to true labels
    mapping = {}
    for true_label in np.unique(true_labels):
        mode_label = np.bincount(predicted_labels[true_labels == true_label]).argmax()
        mapping[mode_label] = true_label
    mapped_labels = np.array([mapping[label] for label in predicted_labels])
    return accuracy_score(true_labels, mapped_labels)

kmeans_accuracy = clustering_accuracy(y_encoded, kmeans_labels)
gmm_accuracy = clustering_accuracy(y_encoded, gmm_labels)

print(f'K-Means Clustering Accuracy: {kmeans_accuracy:.2f}')
print(f'GMM Clustering Accuracy: {gmm_accuracy:.2f}')