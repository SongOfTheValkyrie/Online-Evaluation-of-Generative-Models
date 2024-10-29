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

import torch
# Get the number of available CUDA devices
num_devices = torch.cuda.device_count()
print(f"Number of available CUDA devices: {num_devices}")

for i in range(num_devices):
    print(f"Device {i}: {torch.cuda.get_device_name(i)}")

if torch.cuda.is_available():
  dev = "cuda:0"
  print(dev)
  device = torch.device(dev)
  # Get CUDA device information
  cuda_device = torch.cuda.get_device_name(device)
  print(f"Device Name: {cuda_device}")
  print(f"Compute Capability: {torch.cuda.get_device_capability(device)}")
else:
    print("CUDA is not available.")

if torch.cuda.is_available():
    device = torch.device("cuda:0")  # Change the index to select a different GPU
    print(f"Using device: {torch.cuda.get_device_name(device)}")
else:
    print("CUDA is not available.")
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
    def __init__(self, roots, transform=None, sample_size=None):
        self.roots = roots if isinstance(roots, list) else [roots]
        self.transform = transform
        self.sample_size = sample_size

        # Get all image paths from multiple directories
        self.images = []
        for root in self.roots:
            self.images.extend([os.path.join(root, f) for f in os.listdir(root) if os.path.isfile(os.path.join(root, f))])
        
        # Filter out any corrupted images during initialization
        #self.images = self._filter_corrupted_images(self.images)

        # Limit to sample_size if specified
        if sample_size is not None:
            self.images = self.images[:sample_size]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = self.images[idx]
        image = Image.open(image_path).convert('RGB')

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

def extract_features(loader, model, device):
    features_list = []
    with torch.no_grad():
        for images, _ in tqdm(loader, desc="Extracting features"):
            images = images.to(device)
            features = model(images)
            features_list.append(features.cpu().numpy())
    return np.concatenate(features_list, axis=0)

# Define transformation
transform = transforms.Compose([
    transforms.Resize((299, 299)),  # InceptionV3 input size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load real dataset using the custom dataset class
real_dataset = ImageFolderWithoutClass(roots=real_images_paths, transform=transform, sample_size=8000)
real_loader = DataLoader(real_dataset, batch_size=32, shuffle=False)

# Load generated datasets, one for each directory in `generated_image_dirs`
gen_datasets = [ImageFolderWithoutClass(roots=[gen_dir], transform=transform, sample_size=6000) for gen_dir in generated_image_dirs]
gen_loaders = [DataLoader(gen_dataset, batch_size=32, shuffle=False) for gen_dataset in gen_datasets]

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

num_clusters = 1000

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


def calculate_ground_truth_filtered(real_features, gen_features_list_filtered, k=5):
    ground_truth = {"coverage": []}
    for gen_features in gen_features_list_filtered:
        coverage, _ = compute_coverage(real_features, gen_features, k)
        ground_truth["coverage"].append(coverage)

    print("Ground Truth coverage: " + str(ground_truth["coverage"]))
    return ground_truth

# Example usage
ground_truth = calculate_ground_truth_filtered(real_features, gen_features_list)

def epsilon_greedy_policy(df, arms, epsilon):
    explore = np.random.binomial(1, epsilon)
    if explore == 1 or len(df) == 0:
        return np.random.choice(arms)
    else:
        scores = df.groupby('Selected_Arm')['Reward'].mean()
        return scores.idxmax()

def run_epsilon_greedy(real_features, gen_features_list, metric_type, n_rounds=10000, epsilon=0.1):
    n_arms = len(gen_features_list)
    
    counts = np.zeros(n_arms)
    total_rewards = np.zeros(n_arms)
    total_regret_eg = 0
    eg_regret_history = []
    eg_selected_arms = []
    cumulative_rewards = []
    mean_rewards = []

    # Determine best possible reward dynamically based on the metric type
    best_possible_reward = 1.0  # Initial assumption for recall or other normalized metrics

    history = pd.DataFrame(columns=['Round', 'Selected_Arm', 'Reward'])

    for t in range(n_rounds):
        arm = epsilon_greedy_policy(history[history['Round'] <= t], np.arange(n_arms), epsilon)
        
        # Select a random subset of 20 images from the pre-extracted features
        gen_features = gen_features_list[arm]
        if len(gen_features) > 20:
            subset_indices = np.random.choice(len(gen_features), 20, replace=False)
            gen_features_subset = gen_features[subset_indices]
        else:
            gen_features_subset = gen_features
        
        metrics = compute_prdc(real_features=real_features, fake_features=gen_features_subset, nearest_k=5)
        reward = metrics[metric_type]
        
        # Adjust best_possible_reward if needed
        if reward > best_possible_reward:
            best_possible_reward = reward
        
        history = pd.concat([history, pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})], ignore_index=True)
        
        counts[arm] += 1
        total_rewards[arm] += reward

        regret = best_possible_reward - reward
        total_regret_eg += regret
        eg_regret_history.append(total_regret_eg)
        eg_selected_arms.append(arm)
        
        cumulative_reward = np.sum(total_rewards)
        mean_reward = cumulative_reward / (t + 1)
        cumulative_rewards.append(cumulative_reward)
        mean_rewards.append(mean_reward)

        # Debugging: Print intermediate results
        print(f"Round: {t+1}, Selected Arm: {arm}, Reward ({metric_type}): {reward}, Best Possible Reward: {best_possible_reward}, Regret: {regret}, Total Regret: {total_regret_eg}")

    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), eg_regret_history, label=f'Epsilon-Greedy Regret ({metric_type})')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Regret')
    plt.title(f'Cumulative Regret over Time for Epsilon-Greedy Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    print(f"Total regret (Epsilon-Greedy, {metric_type}):", total_regret_eg)

    results_df = pd.DataFrame({
        'Round': range(n_rounds),
        'Selected_Arm': eg_selected_arms,
        'Cumulative_Regret': eg_regret_history,
        'Cumulative_Reward': cumulative_rewards,
        'Mean_Reward': mean_rewards
    })

    return results_df

for i in range(1, 11):  # Run the loop 20 times, numbered from 1 to 20
    print(f"Running iteration {i} of epsilon-greedy algorithm...")
    
    # Run epsilon-greedy algorithm
    results_epsilon_greedy = run_epsilon_greedy(real_features, gen_features_list, "coverage", n_rounds=2000, epsilon=0.01)
    
    # Save Epsilon-Greedy results to a uniquely numbered CSV file
    results_filename = f'/visinf/home/vimb11/masterthesis/Masterthesis/greedy/epsilon_greedy_results_coverage_afhq_run_{i}.csv'
    results_epsilon_greedy.to_csv(results_filename, index=False)
    
    print(f"Results saved for iteration {i} to {results_filename}")
# Define the path for the output text file
output_file_path = '/visinf/home/vimb11/masterthesis/Masterthesis/greedy/greedy_ground_truth_afhq.txt'
print(f"Ground truth data has been saved to {output_file_path}")

# Save ground_truth to a text file
with open(output_file_path, 'w') as file:
    # Check if ground_truth is a list or array
    if isinstance(ground_truth, (list, np.ndarray)):
        for item in ground_truth:
            file.write(f"{item}\n")  # Write each item on a new line
    else:
        file.write(str(ground_truth))  # Write the entire content as a string if not iterable
real_images_paths=['/fastdata/vimb11/kaggle/ffhq256/']
generated_image_dirs = [
    '/fastdata/vimb11/FFHQ/trunc_1',
    '/fastdata/vimb11/FFHQ/trunc_0.8',
    '/fastdata/vimb11/FFHQ/trunc_0.6',
    '/fastdata/vimb11/FFHQ/trunc_0.4',
    '/fastdata/vimb11/FFHQ/trunc_0.2',
    '/fastdata/vimb11/FFHQ/trunc_0'
]




class ImageFolderWithoutClass(Dataset):
    def __init__(self, roots, transform=None, sample_size=None):
        self.roots = roots if isinstance(roots, list) else [roots]
        self.transform = transform
        self.sample_size = sample_size

        # Get all image paths from multiple directories
        self.images = []
        for root in self.roots:
            self.images.extend([os.path.join(root, f) for f in os.listdir(root) if os.path.isfile(os.path.join(root, f))])
        
        # Filter out any corrupted images during initialization
        #self.images = self._filter_corrupted_images(self.images)

        # Limit to sample_size if specified
        if sample_size is not None:
            self.images = self.images[:sample_size]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = self.images[idx]
        image = Image.open(image_path).convert('RGB')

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

def extract_features(loader, model, device):
    features_list = []
    with torch.no_grad():
        for images, _ in tqdm(loader, desc="Extracting features"):
            images = images.to(device)
            features = model(images)
            features_list.append(features.cpu().numpy())
    return np.concatenate(features_list, axis=0)

# Define transformation
transform = transforms.Compose([
    transforms.Resize((299, 299)),  # InceptionV3 input size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load real dataset using the custom dataset class
real_dataset = ImageFolderWithoutClass(roots=real_images_paths, transform=transform, sample_size=8000)
real_loader = DataLoader(real_dataset, batch_size=32, shuffle=False)

# Load generated datasets, one for each directory in `generated_image_dirs`
gen_datasets = [ImageFolderWithoutClass(roots=[gen_dir], transform=transform, sample_size=6000) for gen_dir in generated_image_dirs]
gen_loaders = [DataLoader(gen_dataset, batch_size=32, shuffle=False) for gen_dataset in gen_datasets]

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

num_clusters = 1000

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


def calculate_ground_truth_filtered(real_features, gen_features_list_filtered, k=5):
    ground_truth = {"coverage": []}
    for gen_features in gen_features_list_filtered:
        coverage, _ = compute_coverage(real_features, gen_features, k)
        ground_truth["coverage"].append(coverage)

    print("Ground Truth coverage: " + str(ground_truth["coverage"]))
    return ground_truth

# Example usage
ground_truth = calculate_ground_truth_filtered(real_features, gen_features_list)

def epsilon_greedy_policy(df, arms, epsilon):
    explore = np.random.binomial(1, epsilon)
    if explore == 1 or len(df) == 0:
        return np.random.choice(arms)
    else:
        scores = df.groupby('Selected_Arm')['Reward'].mean()
        return scores.idxmax()

def run_epsilon_greedy(real_features, gen_features_list, metric_type, n_rounds=10000, epsilon=0.1):
    n_arms = len(gen_features_list)
    
    counts = np.zeros(n_arms)
    total_rewards = np.zeros(n_arms)
    total_regret_eg = 0
    eg_regret_history = []
    eg_selected_arms = []
    cumulative_rewards = []
    mean_rewards = []

    # Determine best possible reward dynamically based on the metric type
    best_possible_reward = 1.0  # Initial assumption for recall or other normalized metrics

    history = pd.DataFrame(columns=['Round', 'Selected_Arm', 'Reward'])

    for t in range(n_rounds):
        arm = epsilon_greedy_policy(history[history['Round'] <= t], np.arange(n_arms), epsilon)
        
        # Select a random subset of 20 images from the pre-extracted features
        gen_features = gen_features_list[arm]
        if len(gen_features) > 20:
            subset_indices = np.random.choice(len(gen_features), 20, replace=False)
            gen_features_subset = gen_features[subset_indices]
        else:
            gen_features_subset = gen_features
        
        metrics = compute_prdc(real_features=real_features, fake_features=gen_features_subset, nearest_k=5)
        reward = metrics[metric_type]
        
        # Adjust best_possible_reward if needed
        if reward > best_possible_reward:
            best_possible_reward = reward
        
        history = pd.concat([history, pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})], ignore_index=True)
        
        counts[arm] += 1
        total_rewards[arm] += reward

        regret = best_possible_reward - reward
        total_regret_eg += regret
        eg_regret_history.append(total_regret_eg)
        eg_selected_arms.append(arm)
        
        cumulative_reward = np.sum(total_rewards)
        mean_reward = cumulative_reward / (t + 1)
        cumulative_rewards.append(cumulative_reward)
        mean_rewards.append(mean_reward)

        # Debugging: Print intermediate results
        print(f"Round: {t+1}, Selected Arm: {arm}, Reward ({metric_type}): {reward}, Best Possible Reward: {best_possible_reward}, Regret: {regret}, Total Regret: {total_regret_eg}")

    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), eg_regret_history, label=f'Epsilon-Greedy Regret ({metric_type})')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Regret')
    plt.title(f'Cumulative Regret over Time for Epsilon-Greedy Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    print(f"Total regret (Epsilon-Greedy, {metric_type}):", total_regret_eg)

    results_df = pd.DataFrame({
        'Round': range(n_rounds),
        'Selected_Arm': eg_selected_arms,
        'Cumulative_Regret': eg_regret_history,
        'Cumulative_Reward': cumulative_rewards,
        'Mean_Reward': mean_rewards
    })

    return results_df

for i in range(1, 11):  # Run the loop 20 times, numbered from 1 to 20
    print(f"Running iteration {i} of epsilon-greedy algorithm...")
    
    # Run epsilon-greedy algorithm
    results_epsilon_greedy = run_epsilon_greedy(real_features, gen_features_list, "coverage", n_rounds=2000, epsilon=0.01)
    
    # Save Epsilon-Greedy results to a uniquely numbered CSV file
    results_filename = f'/visinf/home/vimb11/masterthesis/Masterthesis/greedy/epsilon_greedy_results_coverage_ffhq_run_{i}.csv'
    results_epsilon_greedy.to_csv(results_filename, index=False)
    
    print(f"Results saved for iteration {i} to {results_filename}")

# Define the path for the output text file
output_file_path = '/visinf/home/vimb11/masterthesis/Masterthesis/greedy/greedy_ground_truth_ffhq.txt'

# Save ground_truth to a text file
with open(output_file_path, 'w') as file:
    # Check if ground_truth is a list or array
    if isinstance(ground_truth, (list, np.ndarray)):
        for item in ground_truth:
            file.write(f"{item}\n")  # Write each item on a new line
    else:
        file.write(str(ground_truth))  # Write the entire content as a string if not iterable

print(f"Ground truth data has been saved to {output_file_path}")
