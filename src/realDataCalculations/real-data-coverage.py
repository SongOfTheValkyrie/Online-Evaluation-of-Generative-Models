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

real_images_path = '/fastdata/vimb11/kaggle/ffhq256/'
generated_image_dirs = [
    '/fastdata/vimb11/generated_images/ffhq256-efficient-vdvae/',
    '/fastdata/vimb11/generated_images/ffhq256-projected-gan/',
    '/fastdata/vimb11/generated_images/ffhq256-ldm/',
    '/fastdata/vimb11/generated_images/ffhq256-stylenat/',
    '/fastdata/vimb11/generated_images/ffhq256-insgen/',
    '/fastdata/vimb11/generated_images/ffhq256-stylegan-xl/'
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
real_dataset = ImageFolderWithoutClass(roots=real_images_path, transform=transform, sample_size=10000)
real_loader = DataLoader(real_dataset, batch_size=32, shuffle=False)

# Load generated datasets, one for each directory in `generated_image_dirs`
gen_datasets = [ImageFolderWithoutClass(roots=[gen_dir], transform=transform, sample_size=4000) for gen_dir in generated_image_dirs]
gen_loaders = [DataLoader(gen_dataset, batch_size=32, shuffle=False) for gen_dataset in gen_datasets]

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

def ucb_select_arm(counts, t_samples, coverage_data, real_features, r_X_i, C=0.01, delta=0.1, M=400):
    n_arms = len(counts)
    ucb_values = np.zeros(n_arms)
    number_of_samples = real_features.shape[0] 
    for i in range(n_arms):
        if counts[i] == 0:
            return i  # If an arm has not been selected yet, select it

        #we take generated data from ith arm
        gen_feature = coverage_data[i]
        dist_XY = compute_pairwise_distance(gen_feature, real_features)

        exploration_term = (C * np.log((t_samples[i]+1) / delta) / (t_samples[i]+1))
        print("exploration term ",exploration_term)
        V = np.zeros(number_of_samples)

        for j in range(number_of_samples):
            V[j] = np.mean(dist_XY[:,j] > r_X_i[j])
    
        # Calculate the UCB coverage
        ucb_values[i] = np.mean(1 - (V-exploration_term)**M )
    # Print UCB values with full precision
    print("samples ",t_samples)
    print([f"{ucb_value:.16f}" for ucb_value in ucb_values])
    return np.argmax(ucb_values)

def moving_average(data, window_size):
    return pd.Series(data).rolling(window=window_size).mean().tolist()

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

    # Plot average reward over time
    cumulative_rewards = results_df['Cumulative_Reward'].values
    mean_rewards = results_df['Mean_Reward'].values
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), mean_rewards, label='Average Reward')
    plt.xlabel('Rounds')
    plt.ylabel('Average Reward')
    plt.title('Average Reward over Time for UCB Policy')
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

def run_ucb(real_features, gen_features_list, metric_type="coverage", n_rounds=10, M=400, number_of_samples=20):
    print(M)
    n_arms = len(gen_features_list)
    N = n_arms  # Initialize N to the number of arms
    
    counts = np.zeros(n_arms)
    total_coverage = np.zeros(n_arms)
    total_regret_ucb = 0
    ucb_regret_history = []
    ucb_selected_arms = []
    cumulative_rewards = []
    mean_rewards = []
    instantaneous_regrets = []
    metric_differences = []

    cumulative_metrics = np.zeros(n_arms)
    history = pd.DataFrame(columns=['Round', 'Selected_Arm', 'Reward'])

    real_features = np.asarray(real_features)
    for i in range(len(gen_features_list)):
        gen_features_list[i] = np.asarray(gen_features_list[i])

    # Initialize a list to store all generated features selected for each arm
    cumulative_gen_features = [[] for _ in range(n_arms)]

    print("start calculation expected coverage")
    expected_coverage = compute_expected_coverage(real_features, gen_features_list)
    print(f"Expected Coverage: {expected_coverage}")

    print(f"Real Features - Mean: {np.mean(real_features)}, Std: {np.std(real_features)}, Min: {np.min(real_features)}, Max: {np.max(real_features)}")

    sample_distances = np.linalg.norm(real_features - real_features[0], axis=1)
    plt.hist(sample_distances, bins=30, alpha=0.7, color='blue')
    plt.title('Histogram of Distances for a Sample Feature')
    plt.xlabel('Distance')
    plt.ylabel('Frequency')
    plt.show()

    total_samples_per_arm = np.zeros(n_arms)
    real_nearest_neighbour_distances = compute_nearest_neighbour_distances(real_features, nearest_k=2)

    for t in range(n_rounds):

        arm = ucb_select_arm(counts, total_samples_per_arm, cumulative_gen_features, real_features, real_nearest_neighbour_distances, M=M)

        start_idx = int(total_samples_per_arm[arm])
        end_idx = start_idx + number_of_samples
        
        # Ensure we don't exceed the available data
        if end_idx > len(gen_features_list[arm]):
            end_idx = len(gen_features_list[arm])
        
        gen_features_subset = gen_features_list[arm][start_idx:end_idx]
        

        cumulative_gen_features[arm].extend(gen_features_subset)
        cumulative_gen_features_array = np.array(cumulative_gen_features[arm])

        coverage, radii = compute_coverage(real_features=real_features, fake_features=cumulative_gen_features_array)
        reward = coverage

        radius = np.random.choice(radii)

        if not history.empty:
            history = pd.concat([history, pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})], ignore_index=True)
        else:
            history = pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})

        counts[arm] += 1
        total_coverage[arm] += reward

        cumulative_metrics[arm] = ((counts[arm] - 1) * cumulative_metrics[arm] + reward) / counts[arm]
        cumulative_reward = cumulative_metrics[arm]

        regret = max(ground_truth["coverage"]) - cumulative_reward
        #regret = 1 - cumulative_reward
        total_regret_ucb += regret
        ucb_regret_history.append(total_regret_ucb)
        ucb_selected_arms.append(arm)
 
        mean_reward = np.sum(total_coverage) / (t + 1)
        cumulative_rewards.append(cumulative_reward)
        mean_rewards.append(mean_reward)

        instantaneous_regrets.append(regret)

        metric_difference = abs(expected_coverage - cumulative_reward)
        metric_differences.append(metric_difference)

        # Update the number of samples for the selected arm
        total_samples_per_arm[arm] += number_of_samples

        print(f"Round: {t+1}, Selected Arm: {arm}, Cumulative Coverage: {coverage}, Reward ({metric_type}): {reward}, Expected Coverage: {expected_coverage}, Difference: {metric_difference}, Regret: {regret}, Total Regret: {total_regret_ucb}, Radius: {radius}")

    window_size = 50
    smoothed_inst_regrets = moving_average(instantaneous_regrets, window_size)
    smoothed_metric_differences = moving_average(metric_differences, window_size)

    # Plot Cumulative Regret over Time
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), ucb_regret_history, label=f'UCB Regret ({metric_type})')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Regret')
    plt.title(f'Cumulative Regret over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot Cumulative Regret over Time for UCB Coverage with dots
    plt.figure(figsize=(12,6))  # Adjust the figure size to be small, like your example
    plt.plot(range(n_rounds), ucb_regret_history, label='Coverage-UCB', marker='o', linestyle='-', color='blue', markersize=5)
    plt.xlabel('Step')  # Label x-axis as 'Step'
    plt.ylabel('Total Regret')  # Y-axis as 'Total Regret'
    plt.legend(loc='best')  # Position the legend
    plt.grid(True)  # Enable grid
    plt.tight_layout()  # Ensure better spacing and fit
    plt.show()


    # Plot Instantaneous Regret over Time
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), instantaneous_regrets, label=f'UCB Instantaneous Regret ({metric_type})')
    plt.plot(range(n_rounds), smoothed_inst_regrets, label=f'Smoothed UCB Instantaneous Regret ({metric_type})', color='orange')
    plt.xlabel('Rounds')
    plt.ylabel('Instantaneous Regret')
    plt.title(f'Instantaneous Regret over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot Instantaneous Regret over Time for UCB Coverage with dots
    plt.figure(figsize=(12,6))  # Adjust figure size to match
    plt.plot(range(n_rounds), smoothed_inst_regrets, label='Coverage-UCB', marker='o', linestyle='-', color='blue', markersize=5)
    plt.xlabel('Step')  # Label x-axis as 'Step'
    plt.ylabel('Average Regret')  # Y-axis as 'Average Regret'
    plt.legend(loc='best')  # Position the legend in a similar way
    plt.grid(True)  # Enable grid
    plt.tight_layout()  # Adjust layout for spacing
    plt.show()


    # Plot Coverage Difference over Time
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), metric_differences, label=f'{metric_type.capitalize()} Difference')
    plt.plot(range(n_rounds), smoothed_metric_differences, label=f'Smoothed {metric_type.capitalize()} Difference', color='orange')
    plt.xlabel('Rounds')
    plt.ylabel(f'{metric_type.capitalize()} Difference')
    plt.title(f'{metric_type.capitalize()} Difference over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot Coverage Difference over Time for UCB Coverage with dots
    plt.figure(figsize=(12,6))  # Small figure size for compact layout
    plt.plot(range(n_rounds), smoothed_metric_differences, label='Coverage-UCB', marker='o', linestyle='-', color='blue', markersize=5)
    plt.xlabel('Step')  # X-axis as 'Step'
    plt.ylabel('Optimal pick ratio')  # Y-axis as 'Optimal pick ratio'
    plt.legend(loc='best')  # Adjust legend location
    plt.grid(True)  # Enable grid
    plt.tight_layout()  # Ensure better layout and fit
    plt.show()


    print(f"Total regret (UCB, {metric_type}):", total_regret_ucb)

    results_df = pd.DataFrame({
        'Round': range(n_rounds),
        'Selected_Arm': ucb_selected_arms,
        'Cumulative_Regret': ucb_regret_history,
        'Cumulative_Reward': cumulative_rewards,
        'Mean_Reward': mean_rewards,
        'Metric_Difference': metric_differences
    })

    return results_df

results_df = run_ucb(real_features, gen_features_list, metric_type="coverage", n_rounds=2000)
results_filename = f'/visinf/home/vimb11/masterthesis/Masterthesis/real/ucb_coverage_ffhq.csv'
results_df.to_csv(results_filename, index=False)