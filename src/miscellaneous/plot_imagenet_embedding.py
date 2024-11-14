import os
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Load real features
real_features = torch.load('/research/d2/rshr/plappert/features/imagenet/real_features_imagenet.pt')

# Define directory to save plots
save_dir = '/research/d2/rshr/plappert/plots/imagenet_clusters'
os.makedirs(save_dir, exist_ok=True)

# Define labels for real features if available (if you don't have labels, use a placeholder)
# Example: real_labels = ...
# If no labels are provided, set labels to a default, like a single color
real_labels = [0] * len(real_features)  # Replace with actual labels if available

# Plot function for clusters
def plot_clusters(features, labels, title):
    plt.figure(figsize=(10, 7))
    plt.scatter(features[:, 0], features[:, 1], c=labels, cmap='viridis', s=2)
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.colorbar()
    plt.savefig(os.path.join(save_dir, f'{title}.png'))
    plt.show()

# Reduce dimensionality to 2D using PCA for visualization
pca = PCA(n_components=2)
real_features_2d = pca.fit_transform(real_features)

# Plot real feature clusters
plot_clusters(real_features_2d, real_labels, 'Real Image Clusters')
