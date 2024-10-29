import os
import glob
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision.models as models
import numpy as np
import pandas as pd
from PIL import Image,  UnidentifiedImageError
from torch.utils.data import Dataset
from tqdm import tqdm
import matplotlib.pyplot as plt
from prdc import compute_prdc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import sklearn.metrics
import math
import random
from PIL import Image, ImageFilter, UnidentifiedImageError
import cv2

import torch

# Get the number of available CUDA devices
num_devices = torch.cuda.device_count()
print(f"Number of available CUDA devices: {num_devices}")

for i in range(num_devices):
    print(f"Device {i}: {torch.cuda.get_device_name(i)}")

if torch.cuda.is_available():
  dev = "cuda:2"
  print(dev)
  device = torch.device(dev)
  # Get CUDA device information
  cuda_device = torch.cuda.get_device_name(device)
  print(f"Device Name: {cuda_device}")
  print(f"Compute Capability: {torch.cuda.get_device_capability(device)}")
else:
    print("CUDA is not available.")

if torch.cuda.is_available():
    device = torch.device("cuda:2")  # Change the index to select a different GPU
    print(f"Using device: {torch.cuda.get_device_name(device)}")
else:
    print("CUDA is not available.")

# Paths to your directories for real and generated images
generated_image_dirs = [
    '/fastdata/vimb11/AFHQ/trunc_1',
    '/fastdata/vimb11/AFHQ/trunc_0.8',
    '/fastdata/vimb11/AFHQ/trunc_0.6',
    '/fastdata/vimb11/AFHQ/trunc_0.4',
    '/fastdata/vimb11/AFHQ/trunc_0.2',
    '/fastdata/vimb11/AFHQ/trunc_0'
]
# Directory to save the plots
save_dir = "/visinf/home/vimb11/masterthesis/Masterthesis/output/"

# Paths to your directories for real images
real_images_paths = [
    '/fastdata/vimb11/AFHQ/afhq/train/dog',
    '/fastdata/vimb11/AFHQ/afhq/train/cat',
    '/fastdata/vimb11/AFHQ/afhq/train/wild'
]

class ImageFolderWithoutClass(Dataset):
    def __init__(self, roots, transform=None, sample_size=None, blur_percentage=0):
        self.roots = roots if isinstance(roots, list) else [roots]
        self.transform = transform
        self.sample_size = sample_size
        self.blur_percentage = blur_percentage

        # Get all image paths from multiple directories
        self.images = []
        for root in self.roots:
            self.images.extend([os.path.join(root, f) for f in os.listdir(root) if os.path.isfile(os.path.join(root, f))])

        # Filter out any corrupted images during initialization
        # self.images = self._filter_corrupted_images(self.images)

        # Limit to sample_size if specified
        if self.sample_size is not None and len(self.images) > self.sample_size:
            self.images = random.sample(self.images, self.sample_size)

        # Determine which images to blur
        self.blur_indices = set(random.sample(range(len(self.images)), int(self.blur_percentage * len(self.images))))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = self.images[idx]
        try:
            image = Image.open(image_path).convert('RGB')
        except (OSError, UnidentifiedImageError, IOError):
            # Return a black image if the original one is corrupted
            image = Image.new('RGB', (256, 256), (0, 0, 0))

        if idx in self.blur_indices:
            image = image.filter(ImageFilter.GaussianBlur(radius=5))

        if self.transform:
            image = self.transform(image)

        return image, idx
    
    def _filter_corrupted_images(self, image_paths):
        valid_images = []
        for image_path in tqdm(image_paths, desc="Filtering corrupted images"):
            try:
                img = Image.open(image_path)
                img.verify()  # Verify that it is, indeed an image
                img.close()  # Close the image file
                valid_images.append(image_path)
            except (UnidentifiedImageError, IOError):
                continue
        return valid_images
    
    def visualize_samples(self, num_samples=10):
        fig, axes = plt.subplots(1, num_samples, figsize=(20, 5))
        for i, idx in enumerate(np.random.choice(len(self.images), num_samples, replace=False)):
            img_path = self.images[idx]
            img = Image.open(img_path).convert('RGB')
            img = np.array(img)
            axes[i].imshow(img)
            axes[i].axis('off')
        plt.show()


def compute_variance_of_laplacian(image):
    image_np = image.permute(1, 2, 0).numpy()  # Convert to (height, width, channels)
    image_np = cv2.convertScaleAbs(image_np, alpha=(255.0 / image_np.max()))  # Convert to uint8
    image_gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    return cv2.Laplacian(image_gray, cv2.CV_64F).var()

def calculate_laplacian_variance(dataset, num_images=200):
    indices = random.sample(range(len(dataset)), num_images)
    variances = []
    for idx in indices:
        image = dataset[idx]
        variance = compute_variance_of_laplacian(image[0])
        variances.append(variance)
    return variances

# Define transformation
transform = transforms.Compose([
    transforms.Resize((299, 299)),  # InceptionV3 input size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Define blur percentages for different generated image directories
blur_percentages = [0.8,0.6,0.4,0.8,0.5,0] 
# Load real dataset using the custom dataset class
real_dataset = ImageFolderWithoutClass(roots=real_images_paths, transform=transform, sample_size=10000)
real_loader = DataLoader(real_dataset, batch_size=32, shuffle=False)

# Load generated datasets, one for each directory in `generated_image_dirs` and corresponding blur percentage
gen_datasets = [ImageFolderWithoutClass(roots=[gen_dir], transform=transform, sample_size=2000, blur_percentage=blur) 
                for gen_dir, blur in zip(generated_image_dirs, blur_percentages)]

# Create data loaders for each generated dataset
gen_loaders = [DataLoader(gen_dataset, batch_size=32, shuffle=False) for gen_dataset in gen_datasets]

# Print the size of the real dataset
print(len(real_dataset))

# Visualize samples from each generated dataset
for gen_dataset, gen_dir in zip(gen_datasets, generated_image_dirs):
    print(f"Visualizing samples from {gen_dir}")
    gen_dataset.visualize_samples(num_samples=10)

# Feature extractor model setup
model = models.inception_v3(pretrained=True, aux_logits=True)
model.fc = torch.nn.Identity()  # Remove the classification layer
model.eval()
model.to(device)

def extract_features(loader, model, device):
    features_list = []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            features = model(images)
            features_list.append(features.cpu().numpy())
    return np.concatenate(features_list, axis=0)
print(len(real_loader))
# Extract features for real images
real_features = extract_features(real_loader, model, device)

# Extract features for generated images
gen_features_list = [extract_features(loader, model, device) for loader in gen_loaders]

import matplotlib.pyplot as plt
import random

def show_images(dataset, num_images=5):
    plt.figure(figsize=(15, 15))
    indices = random.sample(range(len(dataset)), num_images)
    for i, idx in enumerate(indices):
        image, _ = dataset[idx]
        image = image.permute(1, 2, 0).numpy()  # Change dimensions for plotting
        image = (image * 0.224) + 0.456  # Unnormalize the image
        image = np.clip(image, 0, 1)  # Ensure the pixel values are in the correct range
        plt.subplot(1, num_images, i + 1)
        plt.imshow(image)
        plt.axis('off')
    plt.show()

# Show some real images
print("Real Images:")
show_images(real_dataset)

# Show some generated images for each architecture with the blurring effect
for gen_dataset, gen_dir in zip(gen_datasets, generated_image_dirs):
    print(f"Generated Images from {gen_dir}:")
    show_images(gen_dataset)

num_clusters = 10

# Combine real and generated features for clustering
all_features = np.concatenate([real_features] + gen_features_list, axis=0)

# Perform K-Means clustering
kmeans = KMeans(n_clusters=num_clusters, random_state=0)
kmeans.fit(all_features)

# Get the cluster labels
labels = kmeans.labels_

# Split the labels back into real and generated
real_labels = labels[:len(real_features)]
gen_labels_list = [labels[len(real_features) + sum(len(gf) for gf in gen_features_list[:i]):len(real_features) + sum(len(gf) for gf in gen_features_list[:i + 1])] for i in range(len(gen_features_list))]

# Save the cluster labels for further analysis
np.save(os.path.join(save_dir, 'real_labels.npy'), real_labels)
for i, gen_labels in enumerate(gen_labels_list):
    np.save(os.path.join(save_dir, f'gen_labels_{i}.npy'), gen_labels)

# Plot the results
def plot_clusters(features, labels, title):
    plt.figure(figsize=(10, 7))
    plt.scatter(features[:, 0], features[:, 1], c=labels, cmap='viridis', s=2)
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.colorbar()
    plt.savefig(os.path.join(save_dir, f'{title}.png'))
    plt.show()

# For visualization purposes, reduce the dimensionality of the features to 2D using PCA or t-SNE
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
real_features_2d = pca.fit_transform(real_features)
gen_features_2d_list = [pca.transform(gen_features) for gen_features in gen_features_list]

plot_clusters(real_features_2d, real_labels, 'Real Image Clusters')
for i, gen_features_2d in enumerate(gen_features_2d_list):
    plot_clusters(gen_features_2d, gen_labels_list[i], f'Generated Image Clusters {i}')

#using https://github.com/clovaai/generative-evaluation-prdc/blob/master/prdc/prdc.py

def compute_pairwise_distance(data_x, data_y=None):
    """
    Args:
        data_x: numpy.ndarray([N, feature_dim], dtype=np.float32)
        data_y: numpy.ndarray([N, feature_dim], dtype=np.float32)
    Returns:
        numpy.ndarray([N, N], dtype=np.float32) of pairwise distances.
    """
    if data_y is None:
        data_y = data_x
    dists = sklearn.metrics.pairwise_distances(
        data_x, data_y, metric='euclidean', n_jobs=8)
    return dists

"""
def get_kth_value(unsorted, k, axis=-1):
    indices = np.argpartition(unsorted, k, axis=axis)[..., :k]
    k_smallests = np.take_along_axis(unsorted, indices, axis=axis)
    kth_values = k_smallests.max(axis=axis)
    return kth_values"""

def get_kth_value(unsorted, k, axis=-1):
    """
    Args:
        unsorted: numpy.ndarray of any dimensionality.
        k: int
    Returns:
        kth values along the designated axis using the median of the k smallest values.
    """
    indices = np.argpartition(unsorted, k, axis=axis)[..., :k]
    k_smallests = np.take_along_axis(unsorted, indices, axis=axis)
    median_values = np.median(k_smallests, axis=axis)
    return median_values


def compute_nearest_neighbour_distances(input_features, nearest_k):
    """
    Args:
        input_features: numpy.ndarray([N, feature_dim], dtype=np.float32)
        nearest_k: int
    Returns:
        Distances to kth nearest neighbours.
    """
    distances = compute_pairwise_distance(input_features)
    radii = get_kth_value(distances, k=nearest_k + 1, axis=-1)
    return radii
    
def radius_function(real_features, x_i, k=5):
    x_i = np.array(x_i).reshape(1, -1)
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(real_features)
    distances, _ = nbrs.kneighbors(x_i)
    r_xi = distances[0][-1]
    return r_xi

"""
def radius_function(real_features, x_i, k=5):
    x_i = np.array(x_i).reshape(1, -1)
    distances = compute_pairwise_distance(real_features, x_i)
    r_xi = get_kth_value(distances, k, axis=0)
    # Print intermediate values
    print(f"x_i: {x_i}")
    print("k",k)
    print(f"max distances: {max(distances)}")
    print(f"r_xi: {r_xi}")
    return r_xi[0]
"""

def compute_coverage(real_features, fake_features, k=5):
    radii = compute_nearest_neighbour_distances(real_features, k)
    distances = compute_pairwise_distance(fake_features, real_features)
    
    coverages = []
    for i, r_xi in enumerate(radii):
        found = np.any(distances[:, i] < r_xi)
        coverages.append(found)
    
    coverage = np.mean(coverages)
    return coverage, radii


def compute_expected_coverage(real_features, gen_features_list, k=5):
    radii = compute_nearest_neighbour_distances(real_features, k)
    all_gen_features = np.concatenate(gen_features_list, axis=0)
    
    # Compute coverage probabilities using vectorized operations
    distances = compute_pairwise_distance(all_gen_features, real_features)
    
    probabilities = []
    for i, r_xi in enumerate(radii):
        prob_outside = np.mean(distances[:, i] > r_xi)
        probabilities.append(1 - prob_outside)
    
    expected_coverage = np.mean(probabilities)
    return expected_coverage


def calculate_ground_truth(real_features, gen_features_list_filtered,alpha=0.25, k=5):
    ground_truth = {"precision": [], "density": [], "coverage": []}
    
    # Calculate precision and density
    for gen_features in gen_features_list_filtered:
        metrics = compute_prdc(real_features=real_features, fake_features=gen_features, nearest_k=5)
        ground_truth["precision"].append(metrics["precision"])
        ground_truth["density"].append(metrics["density"])

    # Calculate coverage
    for gen_features in gen_features_list_filtered:
        coverage, _ = compute_coverage(real_features, gen_features, k)
        ground_truth["coverage"].append(coverage)

    print("Ground Truth density: " + str(ground_truth["density"]))
    print("Ground Truth coverage: " + str(ground_truth["coverage"]))

    combined_score = alpha * np.array(ground_truth["coverage"]) + (1 - alpha) * np.array(ground_truth["density"])
    print("combined score: ",str(combined_score))

    return ground_truth

def ucb_coverage(counts, t_samples, coverage_data, real_features, r_X_i, arm, C=0.01, delta=0.1, M=500):
    number_of_samples = real_features.shape[0]
    
    # Get generated feature for the ith arm
    gen_feature = coverage_data[arm]
    dist_XY = compute_pairwise_distance(gen_feature, real_features)
    
    # Exploration term for coverage
    exploration_term_coverage = (C * np.log((t_samples[arm] + 1) / delta) / (t_samples[arm] + 1))
    
    V = np.zeros(number_of_samples)
    for j in range(number_of_samples):
        V[j] = np.mean(dist_XY[:, j] > r_X_i[j])
    
    # Calculate the UCB coverage value
    coverage_ucb_value = np.mean(1 - (V - exploration_term_coverage) ** M)
    
    return coverage_ucb_value

# Function to calculate the UCB value for density
def ucb_density(df, counts, arm, delta=0.05):
    # Check if the arm has been selected before
    if arm in df['Selected_Arm'].values:
        arm_rewards = df[df['Selected_Arm'] == arm]['Reward']
        average_reward_density = arm_rewards.mean()
        times_selected_density = len(arm_rewards)
        
        # Exploration term for density
        exploration_term_density = math.sqrt((math.log(sum(counts) / delta)) / (2 * times_selected_density))
        density_ucb_value = average_reward_density + exploration_term_density
    else:
        # If the arm hasn't been selected, return a high value to encourage exploration
        density_ucb_value = float('inf')
    
    return density_ucb_value

def combined_ucb_select_arm(counts, t_samples, coverage_data, density_data, real_features, r_X_i, df, alpha, n_arms):
    ucb_values = np.zeros(n_arms)
    print("combined number arms",n_arms)
    coverage_ucb_values = np.zeros(n_arms)  # To store coverage UCB values separately
    density_ucb_values = np.zeros(n_arms)  # To store density UCB values separately
    
    for i in range(n_arms):
        if counts[i] == 0:
            return i, i, i  

        # Calculate the UCB value for coverage
        coverage_ucb_value = ucb_coverage(counts, t_samples, coverage_data, real_features, r_X_i, i,alpha)
        coverage_ucb_values[i] = coverage_ucb_value  # Store pure coverage UCB value
        
        # Calculate the UCB value for density
        density_ucb_value = ucb_density(df, counts, i, alpha)
        density_ucb_values[i] = density_ucb_value  # Store pure density UCB value
        # Combine both UCB values based on alpha
        
    # Normalize UCB values before combining
    if np.max(coverage_ucb_values) > 0:
        coverage_ucb_values /= np.max(coverage_ucb_values)
    if np.max(density_ucb_values) > 0:
        density_ucb_values /= np.max(density_ucb_values)

    # Combine both UCB values based on alpha
    for i in range(n_arms):
        ucb_values[i] = alpha * coverage_ucb_values[i] + (1 - alpha) * density_ucb_values[i]

    # Print UCB values for both coverage and density separately
    print("Coverage UCB values: ", coverage_ucb_values)
    print("Density UCB values: ", density_ucb_values)

    # Print combined UCB values
    print("Combined UCB values (with alpha): ", ucb_values)

    # Show what arm would have been picked if we only used coverage or density
    best_coverage_arm = np.argmax(coverage_ucb_values)
    best_density_arm = np.argmax(density_ucb_values)
    
    print(f"Arm selected using only coverage UCB: {best_coverage_arm}")
    print(f"Arm selected using only density UCB: {best_density_arm}")

    # Return the arm based on the combined UCB values, and the best arms for coverage and density
    return np.argmax(ucb_values), best_coverage_arm, best_density_arm

def analyze_optimal_arm_selection(results_df, optimal_arm, n_rounds, n_arms):
    # Extract selected arms from the results dataframe
    ucb_selected_arms = results_df['Selected_Arm'].values
    
    # Determine optimal arm selections
    optimal_arm_selections = [1 if arm == optimal_arm else 0 for arm in ucb_selected_arms]
    
    # Cumulative count of optimal arm selections
    cumulative_optimal_selections = np.cumsum(optimal_arm_selections)
    
    # Plot cumulative optimal arm selections
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), cumulative_optimal_selections, label=f'Cumulative Optimal Arm Selections (Arm {optimal_arm})')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Optimal Arm Selections')
    plt.title('Cumulative Optimal Arm Selections over Time for UCB Policy')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot cumulative rewards over time for both coverage and density in one plot
    cumulative_rewards_coverage = results_df['Cumulative_Reward_Coverage'].values
    cumulative_rewards_density = results_df.get('Cumulative_Reward_Density', np.zeros(n_rounds))
    
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), cumulative_rewards_coverage, label='Cumulative Reward (Coverage)', color='blue')
    plt.plot(range(n_rounds), cumulative_rewards_density, label='Cumulative Reward (Density)', color='orange', linestyle='--')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Rewards')
    plt.title('Cumulative Rewards over Time (Coverage and Density)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Separate plot for cumulative regrets for coverage
    cumulative_regret_coverage = results_df['Cumulative_Regret_Coverage'].values
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), cumulative_regret_coverage, label='Cumulative Regret (Coverage)', color='blue')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Regret (Coverage)')
    plt.title('Cumulative Regret over Time (Coverage)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Separate plot for cumulative regrets for density
    cumulative_regret_density = results_df['Cumulative_Regret_Density'].values
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), cumulative_regret_density, label='Cumulative Regret (Density)', color='orange', linestyle='--')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Regret (Density)')
    plt.title('Cumulative Regret over Time (Density)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Calculate the percentage of each arm picked
    arm_counts = np.bincount(ucb_selected_arms, minlength=n_arms)
    arm_percentages = (arm_counts / n_rounds) * 100

    # Create a DataFrame with the percentages
    arm_selection_df = pd.DataFrame({
        'Arm': range(n_arms),
        'Count': arm_counts,
        'Percentage': arm_percentages
    })

    # Plot percentage of each arm picked
    plt.figure(figsize=(12, 6))
    plt.bar(range(n_arms), arm_percentages, tick_label=[f'Arm {i}' for i in range(n_arms)])
    plt.xlabel('Arms')
    plt.ylabel('Percentage of Selections')
    plt.title('Percentage of Arm Selections over Time for UCB Policy')
    plt.grid(True)
    plt.show()

    print(arm_selection_df)
    return arm_selection_df

def density_calculations(total_regret_ucb,ucb_regret_history,arm, gen_features_list, t, real_features, counts, total_rewards, cumulative_metrics, history, number_of_samples, metric_type="density"):
    # Select a random subset of features for density calculation
    gen_features = gen_features_list[arm]
    if len(gen_features) > number_of_samples:
        subset_indices = np.random.choice(len(gen_features), number_of_samples, replace=False)
        gen_features_subset = gen_features[subset_indices]
    else:
        gen_features_subset = gen_features

    # Compute density-related metrics using PRDC
    metrics = compute_prdc(real_features=real_features, fake_features=gen_features_subset, nearest_k=5)
    reward = metrics[metric_type]

    # Update counts and total rewards
    counts[arm] += 1
    total_rewards[arm] += reward

    ground_truth_value = ground_truth[metric_type][arm]

    # Calculate cumulative metrics and reward
    cumulative_metrics[arm] = ((counts[arm] - 1) * cumulative_metrics[arm] + reward) / counts[arm]
    cumulative_reward = cumulative_metrics[arm]

    # Calculate regret based on ground truth
    regret = ground_truth_value - cumulative_reward

    # Calculate and store the difference from ground truth
    metric_difference = abs(ground_truth_value - cumulative_reward)

    # Update history for tracking
    if not history.empty:
        history = pd.concat([history, pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})], ignore_index=True)
    else:
        history = pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})
    total_regret_ucb += regret
    ucb_regret_history.append(total_regret_ucb)
    return ucb_regret_history,cumulative_reward, reward, regret, metric_difference

import matplotlib.pyplot as plt
import pandas as pd

def moving_average(data, window_size):
    return pd.Series(data).rolling(window=window_size).mean().tolist()

def plot_ucb_results(n_rounds, ucb_regret_history_coverage, instantaneous_regrets_coverage, cumulative_rewards_coverage, metric_differences_coverage,
                     ucb_regret_history_density, instantaneous_regrets_density, cumulative_rewards_density, metric_differences_density, window_size=10):
    
    # Cumulative Regret for Coverage
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), ucb_regret_history_coverage, label='Cumulative Regret (Coverage)')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Regret')
    plt.title('Cumulative Regret Over Time for Coverage')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Cumulative Regret for Density
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), ucb_regret_history_density, label='Cumulative Regret (Density)', color='orange')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Regret')
    plt.title('Cumulative Regret Over Time for Density')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Instantaneous Regret for Coverage (with smoothing)
    plt.figure(figsize=(12, 6))
    smoothed_inst_regrets_coverage = moving_average(instantaneous_regrets_coverage, window_size)
    plt.plot(range(n_rounds), instantaneous_regrets_coverage, label='Instantaneous Regret (Coverage)')
    plt.plot(range(n_rounds), smoothed_inst_regrets_coverage, label='Smoothed Instantaneous Regret (Coverage)', color='orange')
    plt.xlabel('Rounds')
    plt.ylabel('Instantaneous Regret')
    plt.title('Instantaneous Regret Over Time for Coverage')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Instantaneous Regret for Density (with smoothing)
    plt.figure(figsize=(12, 6))
    smoothed_inst_regrets_density = moving_average(instantaneous_regrets_density, window_size)
    plt.plot(range(n_rounds), instantaneous_regrets_density, label='Instantaneous Regret (Density)')
    plt.plot(range(n_rounds), smoothed_inst_regrets_density, label='Smoothed Instantaneous Regret (Density)', color='orange')
    plt.xlabel('Rounds')
    plt.ylabel('Instantaneous Regret')
    plt.title('Instantaneous Regret Over Time for Density')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Sliding Rewards for Coverage
    plt.figure(figsize=(12, 6))
    smoothed_rewards_coverage = moving_average(cumulative_rewards_coverage, window_size)
    plt.plot(range(n_rounds), cumulative_rewards_coverage, label='Cumulative Reward (Coverage)')
    plt.plot(range(n_rounds), smoothed_rewards_coverage, label='Smoothed Cumulative Reward (Coverage)', color='orange')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Reward')
    plt.title('Cumulative Rewards Over Time for Coverage')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Sliding Rewards for Density
    plt.figure(figsize=(12, 6))
    smoothed_rewards_density = moving_average(cumulative_rewards_density, window_size)
    plt.plot(range(n_rounds), cumulative_rewards_density, label='Cumulative Reward (Density)', color='blue')
    plt.plot(range(n_rounds), smoothed_rewards_density, label='Smoothed Cumulative Reward (Density)', color='orange')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Reward')
    plt.title('Cumulative Rewards Over Time for Density')
    plt.legend()
    plt.grid(True)
    plt.show()

def run_ucb(real_features, gen_features_list, n_rounds=100, alpha=0.25, M=250, number_of_samples=20):
    n_arms = len(gen_features_list)
    print("arms ",n_arms)
    counts = np.zeros(n_arms)
    total_coverage = np.zeros(n_arms)
    total_density = np.zeros(n_arms)  # For density tracking
    total_samples_per_arm = np.zeros(n_arms)
    total_regret_ucb_coverage = 0
    total_regret_ucb_density = 0  # Separate regret for density
    total_regret_ucb = 0
    ucb_regret_history = []
    ucb_regret_history_coverage = []
    ucb_regret_history_density = []  # Separate history for density
    ucb_selected_arms = []
    cumulative_rewards_coverage = []
    cumulative_rewards_density = []  # Separate cumulative rewards for density
    mean_rewards_coverage = []
    mean_rewards_density = []  # Separate mean rewards for density
    instantaneous_regrets_coverage = []
    instantaneous_regrets_density = []  # Separate regrets for density
    metric_differences_coverage = []
    metric_differences_density = []  # Separate metric differences for density
    total_rewards_coverage = np.zeros(n_arms)
    total_rewards_density = np.zeros(n_arms)  # Separate total rewards for density

    cumulative_metrics_coverage = np.zeros(n_arms)
    cumulative_metrics_density = np.zeros(n_arms)  # Separate metrics for density
    history = pd.DataFrame(columns=['Round', 'Selected_Arm', 'Reward'])

    real_features = np.asarray(real_features)
    for i in range(len(gen_features_list)):
        gen_features_list[i] = np.asarray(gen_features_list[i])

    # Initialize a list to store all generated features selected for each arm
    cumulative_gen_features = [[] for _ in range(n_arms)]
    total_samples_per_arm = np.zeros(n_arms)

    print("start calculation expected coverage")
    expected_coverage = compute_expected_coverage(real_features, gen_features_list)
    print(f"Expected Coverage: {expected_coverage}")

    real_nearest_neighbour_distances = compute_nearest_neighbour_distances(real_features, nearest_k=2)

    best_coverage_arms = []
    best_density_arms = []

    for t in range(n_rounds):

        # Call to the combined_ucb_select_arm function
        arm, best_coverage_arm, best_density_arm = combined_ucb_select_arm(counts, total_samples_per_arm, cumulative_gen_features, None, real_features, real_nearest_neighbour_distances, history, alpha, n_arms)

        best_coverage_arms.append(best_coverage_arm)
        best_density_arms.append(best_density_arm)

        # Perform density calculations and get the results
        cumulative_density_regret,density_cumulative_reward, density_reward, density_regret, density_metric_difference = density_calculations(total_regret_ucb,ucb_regret_history,
            arm, gen_features_list, t, real_features, counts, total_rewards_density, cumulative_metrics_density, history, number_of_samples, metric_type="density"
        )
        print("density_cumulative_reward ",density_cumulative_reward)
        
        start_idx = int(total_samples_per_arm[arm])
        end_idx = start_idx + number_of_samples
        
        # Ensure we don't exceed the available data
        if end_idx > len(gen_features_list[arm]):
            end_idx = len(gen_features_list[arm])
        
        gen_features_subset = gen_features_list[arm][start_idx:end_idx]
        
        cumulative_gen_features[arm].extend(gen_features_subset)
        cumulative_gen_features_array = np.array(cumulative_gen_features[arm])

        # Update the total samples count for the selected arm
        total_samples_per_arm[arm] += number_of_samples

        # Coverage calculations
        coverage, radii = compute_coverage(real_features=real_features, fake_features=cumulative_gen_features_array)
        reward_coverage = coverage
        radius = np.random.choice(radii)

        if not history.empty:
            history = pd.concat([history, pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward_coverage]})], ignore_index=True)
        else:
            history = pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward_coverage]})

        counts[arm] += 1
        total_coverage[arm] += reward_coverage

        cumulative_metrics_coverage[arm] = ((counts[arm] - 1) * cumulative_metrics_coverage[arm] + reward_coverage) / counts[arm]
        cumulative_reward_coverage = cumulative_metrics_coverage[arm]

        regret_coverage = max(ground_truth["coverage"]) - cumulative_reward_coverage
        total_regret_ucb_coverage += regret_coverage
        ucb_regret_history_coverage.append(total_regret_ucb_coverage)
        ucb_selected_arms.append(arm)

        # Track cumulative rewards, regrets, and metric differences for coverage
        mean_reward_coverage = np.sum(total_coverage) / (t + 1)
        cumulative_rewards_coverage.append(cumulative_reward_coverage)
        mean_rewards_coverage.append(mean_reward_coverage)
        instantaneous_regrets_coverage.append(regret_coverage)
        metric_difference_coverage = abs(expected_coverage - cumulative_reward_coverage)
        metric_differences_coverage.append(metric_difference_coverage)

        print(f"Coverage Round: {t+1}, Selected Arm: {arm}, Total Samples: {total_samples_per_arm}, Cumulative Coverage: {coverage}, Reward (coverage): {reward_coverage}, Expected Coverage: {expected_coverage}, Difference: {metric_difference_coverage}, Regret: {regret_coverage}, Total Regret: {total_regret_ucb_coverage}, Radius: {radius}")

        # Track cumulative rewards, regrets, and metric differences for density
        total_regret_ucb_density += density_regret
        ucb_regret_history_density.append(total_regret_ucb_density)
        cumulative_rewards_density.append(density_cumulative_reward)
        mean_rewards_density.append(np.sum(total_rewards_density) / (t + 1))
        instantaneous_regrets_density.append(density_regret)
        metric_differences_density.append(density_metric_difference)

        print(f"Density Round: {t+1}, Selected Arm: {arm}, Cumulative Density: {density_cumulative_reward}, Reward (density): {density_reward}, Regret (density): {density_regret}, Total Regret (density): {total_regret_ucb_density}")

    # Plot the selected arms based on coverage and density
    plt.figure(figsize=(12, 6))
    coverage_arm_counts = [best_coverage_arms.count(i) for i in range(n_arms)]
    density_arm_counts = [best_density_arms.count(i) for i in range(n_arms)]

    # Convert to percentages
    coverage_arm_percentages = (np.array(coverage_arm_counts) / len(best_coverage_arms)) * 100
    density_arm_percentages = (np.array(density_arm_counts) / len(best_density_arms)) * 100

    # Plot the coverage arm percentages
    plt.figure(figsize=(12, 6))
    plt.bar(range(n_arms), coverage_arm_percentages, tick_label=[f'Arm {i}' for i in range(n_arms)])
    plt.xlabel('Arms')
    plt.ylabel('Percentage of Selections')
    plt.title('Percentage of Best Coverage Arm Selections')
    plt.grid(True)
    plt.show()

    # Plot the density arm percentages
    plt.figure(figsize=(12, 6))
    plt.bar(range(n_arms), density_arm_percentages, tick_label=[f'Arm {i}' for i in range(n_arms)])
    plt.xlabel('Arms')
    plt.ylabel('Percentage of Selections')
    plt.title('Percentage of Best Density Arm Selections')
    plt.grid(True)
    plt.show()

    # After all rounds, plot both coverage and density
    plot_ucb_results(n_rounds, ucb_regret_history_coverage, instantaneous_regrets_coverage, cumulative_rewards_coverage, metric_differences_coverage,
                     ucb_regret_history_density, instantaneous_regrets_density, cumulative_rewards_density, metric_differences_density)

    print(f"Total regret (UCB, coverage): {total_regret_ucb_coverage}")
    print(f"Total regret (UCB, density): {total_regret_ucb_density}")
    print("cumulative_rewards_density ",cumulative_rewards_density)
    results_df = pd.DataFrame({
        'Round': range(n_rounds),
        'Selected_Arm': ucb_selected_arms,
        'Cumulative_Regret_Coverage': ucb_regret_history_coverage,
        'Cumulative_Reward_Coverage': cumulative_rewards_coverage,
        'Cumulative_Regret_Density': cumulative_density_regret,
        'Cumulative_Reward_Density': cumulative_rewards_density,
        'Mean_Reward_Coverage': mean_rewards_coverage,
        'Mean_Reward_Density': mean_rewards_density,
        'Metric_Difference_Coverage': metric_differences_coverage,
        'Metric_Difference_Density': metric_differences_density
    })

    return results_df
ground_truth = calculate_ground_truth(real_features, gen_features_list)
"""
results_df = run_ucb(real_features, gen_features_list, n_rounds=2000,alpha=0.0001)
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_df], axis=1)
combined_df.to_csv('/visinf/home/vimb11/masterthesis/Masterthesis/union/union_alpha=0.csv', index=False)
print("CSV saved successfully!")

ground_truth = calculate_ground_truth(real_features, gen_features_list)
results_df = run_ucb(real_features, gen_features_list, n_rounds=2000)
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_df], axis=1)
combined_df.to_csv('/visinf/home/vimb11/masterthesis/Masterthesis/union/union_alpha=0_25.csv', index=False)
print("CSV saved successfully!")

ground_truth = calculate_ground_truth(real_features, gen_features_list)
results_df = run_ucb(real_features, gen_features_list, n_rounds=2000,alpha=0.5)
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_df], axis=1)
combined_df.to_csv('/visinf/home/vimb11/masterthesis/Masterthesis/union/union_alpha=0_5.csv', index=False)
print("CSV saved successfully!")

ground_truth = calculate_ground_truth(real_features, gen_features_list)
results_df = run_ucb(real_features, gen_features_list, n_rounds=2000,alpha=0.75)
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_df], axis=1)
combined_df.to_csv('/visinf/home/vimb11/masterthesis/Masterthesis/union/union_alpha=0_75.csv', index=False)
print("CSV saved successfully!")

ground_truth = calculate_ground_truth(real_features, gen_features_list)
results_df = run_ucb(real_features, gen_features_list, n_rounds=2000,alpha=0.9999)
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_df], axis=1)
combined_df.to_csv('/visinf/home/vimb11/masterthesis/Masterthesis/union/union_alpha=1.csv', index=False)
print("CSV saved successfully!")"""