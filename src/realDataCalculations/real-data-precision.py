import os
import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import torchvision.models as models
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, UnidentifiedImageError
from torch.utils.data import Dataset
import random
import cv2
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

class ImageFolderWithoutClass(Dataset):
    def __init__(self, roots, transform=None, sample_size=5000, blur_percentage=0):
        # If roots is a single directory, make it a list
        self.roots = roots if isinstance(roots, list) else [roots]
        self.transform = transform
        self.sample_size = sample_size
        self.blur_percentage = blur_percentage

        # Collect image paths from all directories in roots
        self.image_paths = []
        for root in self.roots:
            self.image_paths.extend([os.path.join(root, fname) for fname in os.listdir(root) if fname.endswith(('png', 'jpg', 'jpeg'))])

        # Randomly sample images if there are more than sample_size images
        if len(self.image_paths) > self.sample_size:
            self.image_paths = random.sample(self.image_paths, self.sample_size)

        # Determine which images to blur
        self.blur_indices = set(random.sample(range(len(self.image_paths)), int(self.blur_percentage * len(self.image_paths))))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except (OSError, UnidentifiedImageError, IOError):
            # Return a black image if the original one is corrupted
            image = Image.new('RGB', (256, 256), (0, 0, 0))

        # Apply blur if the index is in blur_indices
        if idx in self.blur_indices:
            image = image.filter(ImageFilter.GaussianBlur(radius=5))

        # Apply transformations if provided
        if self.transform:
            image = self.transform(image)
        return image, 0

# Define transformation
transform = transforms.Compose([
    transforms.Resize((299, 299)),  # InceptionV3 input size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
"""
# Paths to your directories for real and generated images
real_images_path = '/fastdata/vimb11/kaggle/ffhq256/'
generated_image_dirs = [
    '/fastdata/vimb11/generated_images/ffhq256-efficient-vdvae/',
    '/fastdata/vimb11/generated_images/ffhq256-projected-gan/',
    '/fastdata/vimb11/generated_images/ffhq256-ldm/',
    '/fastdata/vimb11/generated_images/ffhq256-stylenat/',
    '/fastdata/vimb11/generated_images/ffhq256-insgen/',
    '/fastdata/vimb11/generated_images/ffhq256-stylegan-xl/'
]
# Directory to save the plots
save_dir = "/visinf/home/vimb11/masterthesis/Masterthesis/output/"





# Load real dataset using the custom dataset class
real_dataset = ImageFolderWithoutClass(roots=real_images_path, transform=transform, sample_size=8000)
real_loader = DataLoader(real_dataset, batch_size=32, shuffle=False)

# Load generated datasets using the custom dataset class with blurring
blur_percentages = [0,0,0,0,0,0] 
gen_datasets = [ImageFolderWithoutClass(roots=[gen_dir], transform=transform, sample_size=6000, blur_percentage=blur) for gen_dir, blur in zip(generated_image_dirs, blur_percentages)]
gen_loaders = [DataLoader(gen_dataset, batch_size=32, shuffle=False) for gen_dataset in gen_datasets]
real_loader

# Load datasets without blurring
gen_datasets_without = [ImageFolderWithoutClass(roots=gen_dir, transform=transform, sample_size=200) for gen_dir in generated_image_dirs]
gen_loaders_without = [DataLoader(gen_dataset, batch_size=32, shuffle=False) for gen_dataset in gen_datasets_without]

model = models.inception_v3(pretrained=True)
model.fc = torch.nn.Identity()  
model.eval()
model = model.cuda()

def extract_features_and_save_images(loader):
    features = []
    images = []
    with torch.no_grad():
        for batch, _ in loader:
            batch = batch.cuda()
            feat = model(batch)
            features.append(feat.cpu())
            images.append(batch.cpu())
    return torch.cat(features), torch.cat(images)

# Extract features and images for real images
real_features, real_images = extract_features_and_save_images(real_loader)

# Extract features and images for generated images
gen_features_list = []
gen_images_list = []
for loader in gen_loaders:
    features, images = extract_features_and_save_images(loader)
    gen_features_list.append(features)
    gen_images_list.append(images)

#calculate ground truth for ground truth comparison to get regrets and rewards
# Compute ground truth precision for each generated dataset
from prdc import compute_prdc

def calculate_ground_truth():
    ground_truth = {"precision": [], "density": []}
    for gen_features in gen_features_list:
        metrics = compute_prdc(real_features=real_features, fake_features=gen_features, nearest_k=5)
        ground_truth["precision"].append(metrics["precision"])
        ground_truth["density"].append(metrics["density"])

    print("Ground Truth precision: " + str(ground_truth["precision"]))
    print("Ground Truth density: " + str(ground_truth["density"]))
    return ground_truth
ground_truth=calculate_ground_truth()

# skeleton code based on https://jamesrledoux.com/algorithms/bandit-algorithms-epsilon-ucb-exp-python/
# adapted with Hoeffdings inequality, bounded by 0 and 1 (a=0 and b=1)

from prdc import compute_prdc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import cv2

def ucb_select_arm(df, n_arms, total_rounds, delta=0.05):
    ucb_values = []
    for arm in range(n_arms):
        if arm in df['Selected_Arm'].values:
            arm_rewards = df[df['Selected_Arm'] == arm]['Reward']
            average_reward = arm_rewards.mean()
            times_selected = len(arm_rewards)
            confidence =  math.sqrt((math.log(total_rounds / delta)) / (2 * times_selected))
            ucb_value = average_reward + confidence
            # Ensure UCB value does not exceed 1 (bounded between 0 and 1)
            ucb_values.append(ucb_value)
        else:
            # Assign a high UCB value to encourage exploration of untried arms
            ucb_values.append(float('inf'))
    return np.argmax(ucb_values)

# Define a function to calculate moving average
def moving_average(data, window_size):
    return pd.Series(data).rolling(window=window_size).mean().tolist()

# Can pick between precision and density
def run_ucb(real_features, gen_features_list, gen_images_list, metric_type, n_rounds=1000, delta=0.05):
    n_arms = len(gen_features_list)
    
    counts = np.zeros(n_arms)
    total_rewards = np.zeros(n_arms)
    total_regret_ucb = 0
    ucb_regret_history = []
    ucb_selected_arms = []
    cumulative_rewards = []
    mean_rewards = []
    instantaneous_regrets = []
    metric_differences = []
    
    # Initialize cumulative metrics for each arm
    cumulative_metrics = np.zeros(n_arms)

    history = pd.DataFrame(columns=['Round', 'Selected_Arm', 'Reward'])

    for t in range(n_rounds):
        arm = ucb_select_arm(history, n_arms, t + 1, delta)
        
        # Select a random subset of 20 images from the architectures
        gen_features = gen_features_list[arm]
        gen_images = gen_images_list[arm]
        if len(gen_features) > 20:
            subset_indices = np.random.choice(len(gen_features), 20, replace=False)
            gen_features_subset = gen_features[subset_indices]
            gen_images_subset = gen_images[subset_indices]
        else:
            gen_features_subset = gen_features
            gen_images_subset = gen_images
        
        # Compute the metrics using the subset of features
        metrics = compute_prdc(real_features=real_features, fake_features=gen_features_subset, nearest_k=5)
        reward = metrics[metric_type]
        
        if not history.empty:
            history = pd.concat([history, pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})], ignore_index=True)
        else:
            history = pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})
        
        counts[arm] += 1
        total_rewards[arm] += reward

        ground_truth_value = ground_truth[metric_type][arm]

        # Calculate cumulative metrics and reward
        cumulative_metrics[arm] = ((counts[arm] - 1) * cumulative_metrics[arm] + reward) / counts[arm]
        cumulative_reward = cumulative_metrics[arm]

        # Calculate regret based on ground truth
        regret = ground_truth_value - cumulative_reward
        total_regret_ucb += regret
        ucb_regret_history.append(total_regret_ucb)
        ucb_selected_arms.append(arm)
        
        mean_reward = np.sum(total_rewards) / (t + 1)
        cumulative_rewards.append(cumulative_reward)
        mean_rewards.append(mean_reward)

        instantaneous_regrets.append(regret)
        
        # Calculate and store the difference from ground truth
        metric_difference = abs(ground_truth_value - cumulative_reward)
        metric_differences.append(metric_difference)

        # Debugging: Print intermediate results
        print(f"Round: {t+1}, Selected Arm: {arm}, Reward ({metric_type}): {reward}, Ground Truth: {ground_truth_value}, Difference: {metric_difference}, Regret: {regret}, Total Regret: {total_regret_ucb}")

    # Apply moving average to instantaneous regrets
    window_size = 50
    smoothed_inst_regrets = moving_average(instantaneous_regrets, window_size)

    # Plot the cumulative regret
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), ucb_regret_history, label=f'UCB Regret ({metric_type})')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Regret')
    plt.title(f'Cumulative Regret over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot the instantaneous regret
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), instantaneous_regrets, label=f'UCB Instantaneous Regret ({metric_type})')
    plt.plot(range(n_rounds), smoothed_inst_regrets, label=f'Smoothed UCB Instantaneous Regret ({metric_type})', color='orange')
    plt.xlabel('Rounds')
    plt.ylabel('Instantaneous Regret')
    plt.title(f'Instantaneous Regret over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot the metric differences
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), metric_differences, label=f'{metric_type.capitalize()} Difference')
    plt.xlabel('Rounds')
    plt.ylabel(f'{metric_type.capitalize()} Difference')
    plt.title(f'{metric_type.capitalize()} Difference over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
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


results_ucb = run_ucb(real_features, gen_features_list, gen_images_list, "density", n_rounds=1500, delta=0.05)
results_filename = f'/visinf/home/vimb11/masterthesis/Masterthesis/real/ucb_density_ffhq.csv'
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_ucb], axis=1)
combined_df.to_csv(results_filename, index=False)

results_ucb = run_ucb(real_features, gen_features_list, gen_images_list, "precision", n_rounds=1500, delta=0.05)
results_filename = f'/visinf/home/vimb11/masterthesis/Masterthesis/UCB/ucb_precision_ffhq.csv'
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_ucb], axis=1)
combined_df.to_csv(results_filename, index=False)

"""

generated_image_dirs = [
    '/fastdata/vimb11/generated_images/Imagenet256-ADM/',
    '/fastdata/vimb11/generated_images/Imagenet256-ADMG/',
    '/fastdata/vimb11/generated_images/Imagenet256-BigGAN/',
    '/fastdata/vimb11/generated_images/Imagenet256-LDM/',
    '/fastdata/vimb11/generated_images/imagenet256-RQ-Transformer/',
    '/fastdata/vimb11/generated_images/imagenet256-StyleGAN-XL/',
]
 #train data
def get_directory_paths(main_directory):
    directory_paths = []
    # Walk through the main directory and all its subdirectories
    for root, dirs, files in os.walk(main_directory):
        for dir_name in dirs:
            # Join the root with the directory name to get the full path
            full_path = os.path.join(root, dir_name)
            directory_paths.append(full_path)
    return directory_paths

imagenet_main_dir= '/fastdata/vimb11/imagenet/imagenet_dataset/ILSVRC/Data'
# Get all image paths from the directories
real_images_paths = get_directory_paths(imagenet_main_dir)
real_images_path=real_images_paths[2:]
real_images_path

import os
import random
from PIL import Image, ImageFilter, UnidentifiedImageError
from torch.utils.data import Dataset

class ImageFolderWithoutClass_imagenet(Dataset):
    def __init__(self, roots, transform=None, sample_size=5000, blur_percentage=0):
        # If roots is a single directory, make it a list
        self.roots = roots if isinstance(roots, list) else [roots]
        self.transform = transform
        self.sample_size = sample_size
        self.blur_percentage = blur_percentage

        # Collect image paths from all directories in roots (including subdirectories)
        self.image_paths = []
        for root in self.roots:
            for path, _, files in os.walk(root):  # Walk through subdirectories
                for fname in files:
                    if fname.lower().endswith(('png', 'jpg', 'jpeg')):
                        self.image_paths.append(os.path.join(path, fname))

        # Randomly sample images if there are more than sample_size images
        if len(self.image_paths) > self.sample_size:
            self.image_paths = random.sample(self.image_paths, self.sample_size)

        # Determine which images to blur
        self.blur_indices = set(random.sample(range(len(self.image_paths)), int(self.blur_percentage * len(self.image_paths))))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except (OSError, UnidentifiedImageError, IOError):
            # Return a black image if the original one is corrupted
            image = Image.new('RGB', (256, 256), (0, 0, 0))

        # Apply blur if the index is in blur_indices
        if idx in self.blur_indices:
            image = image.filter(ImageFilter.GaussianBlur(radius=5))

        # Apply transformations if provided
        if self.transform:
            image = self.transform(image)
        return image, 0
# Load the real dataset as one large set
real_dataset = ImageFolderWithoutClass_imagenet(roots=real_images_path, transform=transform, sample_size=10000)
real_loader = DataLoader(real_dataset, batch_size=32, shuffle=False)

# Load generated datasets using the custom dataset class with blurring
blur_percentages = [0,0,0,0,0,0]
gen_datasets = [ImageFolderWithoutClass_imagenet(roots=[gen_dir], transform=transform, sample_size=6000, blur_percentage=blur) 
                for gen_dir, blur in zip(generated_image_dirs, blur_percentages)]
gen_loaders = [DataLoader(gen_dataset, batch_size=32, shuffle=False) for gen_dataset in gen_datasets]

# At this point, you can iterate over real_loader and gen_loaders
print(f"Real dataset size: {len(real_dataset)}")
for i, gen_loader in enumerate(gen_loaders):
    print(f"Generated dataset {i} size: {len(gen_datasets[i])}")

# Load datasets without blurring
gen_datasets_without = [ImageFolderWithoutClass(roots=gen_dir, transform=transform, sample_size=200) for gen_dir in generated_image_dirs]
gen_loaders_without = [DataLoader(gen_dataset, batch_size=32, shuffle=False) for gen_dataset in gen_datasets_without]

model = models.inception_v3(pretrained=True)
model.fc = torch.nn.Identity()  
model.eval()
model = model.cuda()

def extract_features_and_save_images(loader):
    features = []
    images = []
    with torch.no_grad():
        for batch, _ in loader:
            batch = batch.cuda()
            feat = model(batch)
            features.append(feat.cpu())
            images.append(batch.cpu())
    return torch.cat(features), torch.cat(images)

# Extract features and images for real images
real_features, real_images = extract_features_and_save_images(real_loader)

# Extract features and images for generated images
gen_features_list = []
gen_images_list = []
for loader in gen_loaders:
    features, images = extract_features_and_save_images(loader)
    gen_features_list.append(features)
    gen_images_list.append(images)

#calculate ground truth for ground truth comparison to get regrets and rewards
# Compute ground truth precision for each generated dataset
from prdc import compute_prdc

def calculate_ground_truth():
    ground_truth = {"precision": [], "density": []}
    for gen_features in gen_features_list:
        metrics = compute_prdc(real_features=real_features, fake_features=gen_features, nearest_k=5)
        ground_truth["precision"].append(metrics["precision"])
        ground_truth["density"].append(metrics["density"])

    print("Ground Truth precision: " + str(ground_truth["precision"]))
    print("Ground Truth density: " + str(ground_truth["density"]))
    return ground_truth
ground_truth=calculate_ground_truth()

# skeleton code based on https://jamesrledoux.com/algorithms/bandit-algorithms-epsilon-ucb-exp-python/
# adapted with Hoeffdings inequality, bounded by 0 and 1 (a=0 and b=1)

from prdc import compute_prdc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import cv2

def ucb_select_arm(df, n_arms, total_rounds, delta=0.05):
    ucb_values = []
    for arm in range(n_arms):
        if arm in df['Selected_Arm'].values:
            arm_rewards = df[df['Selected_Arm'] == arm]['Reward']
            average_reward = arm_rewards.mean()
            times_selected = len(arm_rewards)
            confidence =  math.sqrt((math.log(total_rounds / delta)) / (2 * times_selected))
            ucb_value = average_reward + confidence
            # Ensure UCB value does not exceed 1 (bounded between 0 and 1)
            ucb_values.append(ucb_value)
        else:
            # Assign a high UCB value to encourage exploration of untried arms
            ucb_values.append(float('inf'))
    return np.argmax(ucb_values)

# Define a function to calculate moving average
def moving_average(data, window_size):
    return pd.Series(data).rolling(window=window_size).mean().tolist()

# Can pick between precision and density
def run_ucb(real_features, gen_features_list, gen_images_list, metric_type, n_rounds=1000, delta=0.05):
    n_arms = len(gen_features_list)
    
    counts = np.zeros(n_arms)
    total_rewards = np.zeros(n_arms)
    total_regret_ucb = 0
    ucb_regret_history = []
    ucb_selected_arms = []
    cumulative_rewards = []
    mean_rewards = []
    instantaneous_regrets = []
    metric_differences = []
    
    # Initialize cumulative metrics for each arm
    cumulative_metrics = np.zeros(n_arms)
    history = pd.DataFrame(columns=['Round', 'Selected_Arm', 'Reward'])

    for t in range(n_rounds):
        arm = ucb_select_arm(history, n_arms, t + 1, delta)
        
        # Select a random subset of 20 images from the architectures
        gen_features = gen_features_list[arm]
        gen_images = gen_images_list[arm]
        if len(gen_features) > 20:
            subset_indices = np.random.choice(len(gen_features), 20, replace=False)
            gen_features_subset = gen_features[subset_indices]
            gen_images_subset = gen_images[subset_indices]
        else:
            gen_features_subset = gen_features
            gen_images_subset = gen_images
        
        # Compute the metrics using the subset of features
        metrics = compute_prdc(real_features=real_features, fake_features=gen_features_subset, nearest_k=5)
        reward = metrics[metric_type]
        
        if not history.empty:
            history = pd.concat([history, pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})], ignore_index=True)
        else:
            history = pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})
        
        counts[arm] += 1
        total_rewards[arm] += reward

        ground_truth_value = ground_truth[metric_type][arm]

        # Calculate cumulative metrics and reward
        cumulative_metrics[arm] = ((counts[arm] - 1) * cumulative_metrics[arm] + reward) / counts[arm]
        cumulative_reward = cumulative_metrics[arm]

        # Calculate regret based on ground truth
        regret = ground_truth_value - cumulative_reward
        total_regret_ucb += regret
        ucb_regret_history.append(total_regret_ucb)
        ucb_selected_arms.append(arm)
        
        mean_reward = np.sum(total_rewards) / (t + 1)
        cumulative_rewards.append(cumulative_reward)
        mean_rewards.append(mean_reward)

        instantaneous_regrets.append(regret)
        
        # Calculate and store the difference from ground truth
        metric_difference = abs(ground_truth_value - cumulative_reward)
        metric_differences.append(metric_difference)

        # Debugging: Print intermediate results
        print(f"Round: {t+1}, Selected Arm: {arm}, Reward ({metric_type}): {reward}, Ground Truth: {ground_truth_value}, Difference: {metric_difference}, Regret: {regret}, Total Regret: {total_regret_ucb}")

    # Apply moving average to instantaneous regrets
    window_size = 50
    smoothed_inst_regrets = moving_average(instantaneous_regrets, window_size)

    # Plot the cumulative regret
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), ucb_regret_history, label=f'UCB Regret ({metric_type})')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Regret')
    plt.title(f'Cumulative Regret over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot the instantaneous regret
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), instantaneous_regrets, label=f'UCB Instantaneous Regret ({metric_type})')
    plt.plot(range(n_rounds), smoothed_inst_regrets, label=f'Smoothed UCB Instantaneous Regret ({metric_type})', color='orange')
    plt.xlabel('Rounds')
    plt.ylabel('Instantaneous Regret')
    plt.title(f'Instantaneous Regret over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot the metric differences
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), metric_differences, label=f'{metric_type.capitalize()} Difference')
    plt.xlabel('Rounds')
    plt.ylabel(f'{metric_type.capitalize()} Difference')
    plt.title(f'{metric_type.capitalize()} Difference over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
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


results_ucb = run_ucb(real_features, gen_features_list, gen_images_list, "density", n_rounds=1, delta=0.05)
results_filename = f'/visinf/home/vimb11/masterthesis/Masterthesis/real/ucb_density_imagenet.csv'
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_ucb], axis=1)
combined_df.to_csv(results_filename, index=False)
"""
results_ucb = run_ucb(real_features, gen_features_list, gen_images_list, "precision", n_rounds=1500, delta=0.05)
results_filename = f'/visinf/home/vimb11/masterthesis/Masterthesis/UCB/ucb_precision_imagenet.csv'
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_ucb], axis=1)
combined_df.to_csv(results_filename, index=False)
"""
