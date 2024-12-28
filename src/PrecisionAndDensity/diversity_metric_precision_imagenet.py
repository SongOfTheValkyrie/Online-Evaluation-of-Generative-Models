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
from prdc import compute_prdc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import os
import sklearn
import certifi
os.environ['SSL_CERT_FILE'] = certifi.where()

blur_percentages = [0.85,0.7,0.55,0.4,0.25,0.1,]  # 10% for the first architecture, +15% for each subsequent one
# Load saved feature files
real_features = torch.load('/research/d2/rshr/plappert/features/imagenet/real_features_imagenet.pt')
gen_features_list = [
    torch.load('/research/d2/rshr/plappert/generated_images/features/imagenet/gen_features_ffhq_real_generated_0.pt'),
    torch.load('/research/d2/rshr/plappert/generated_images/features/imagenet/gen_features_ffhq_real_generated_1.pt'),
    torch.load('/research/d2/rshr/plappert/generated_images/features/imagenet/gen_features_ffhq_real_generated_2.pt'),
    torch.load('/research/d2/rshr/plappert/generated_images/features/imagenet/gen_features_ffhq_real_generated_3.pt'),
    torch.load('/research/d2/rshr/plappert/generated_images/features/imagenet/gen_features_ffhq_real_generated_4.pt'),
    torch.load('/research/d2/rshr/plappert/generated_images/features/imagenet/gen_features_ffhq_real_generated_5.pt')
]
def compute_pairwise_distance(data_x, data_y=None):
    """
    Parameters
    ----------
        data_x: numpy.ndarray([N, feature_dim], dtype=np.float32)
        data_y: numpy.ndarray([N, feature_dim], dtype=np.float32)
    Returns
    -------
        numpy.ndarray([N, N], dtype=np.float32) of pairwise distances.
    """
    if data_y is None:
        data_y = data_x
    dists = sklearn.metrics.pairwise_distances(
        data_x, data_y, metric="euclidean", n_jobs=8
    )
    return dists


def get_kth_value(unsorted, k, axis=-1):
    """
    Parameters
    ----------
        unsorted: numpy.ndarray of any dimensionality.
        k: int
        axis: int
    Returns
    -------
        kth values along the designated axis.
    """
    indices = np.argpartition(unsorted, k, axis=axis)[..., :k]
    k_smallests = np.take_along_axis(unsorted, indices, axis=axis)
    kth_values = k_smallests.max(axis=axis)
    return kth_values


def compute_nearest_neighbour_distances(input_features, nearest_k):
    """
    Parameters
    ----------
        input_features: numpy.ndarray([N, feature_dim], dtype=np.float32)
        nearest_k: int
    Returns
    -------
        Distances to kth nearest neighbours.
    """
    distances = compute_pairwise_distance(input_features)
    radii = get_kth_value(distances, k=nearest_k + 1, axis=-1)
    return radii


def compute_prdc(real_features, fake_features, nearest_k,metric="precision"):
    """
    Computes precision, recall, density, and coverage given two manifolds.
    
    Parameters
    ----------
        real_features: numpy.ndarray([N, feature_dim], dtype=np.float32)
        fake_features: numpy.ndarray([N, feature_dim], dtype=np.float32)
        nearest_k: int.
    Returns
    -------
        dict of precision, recall, density, and coverage.
    """
    precision=0
    density=0

    print(
        "Num real: {} Num fake: {}".format(
            real_features.shape[0], fake_features.shape[0]
        )
    )

    real_nearest_neighbour_distances = compute_nearest_neighbour_distances(
        real_features, nearest_k
    )
    distance_real_fake = compute_pairwise_distance(real_features, fake_features)

    if metric=="precision":
        precision = (
            (distance_real_fake < np.expand_dims(real_nearest_neighbour_distances, axis=1))
            .any(axis=0)
            .mean()
        )
    elif metric=="density":
        density = (1.0 / float(nearest_k)) * (
            distance_real_fake < np.expand_dims(real_nearest_neighbour_distances, axis=1)
        ).sum(axis=0).mean()



    return dict(precision=precision, density=density)

def calculate_ground_truth(features,metrics_type):
    nearest_k=5
    ground_truth = {"precision": [], "density": []}
    for gen_features in features:
        metrics = compute_prdc(real_features, gen_features,nearest_k,metrics_type)
        ground_truth["precision"].append(metrics["precision"])
        ground_truth["density"].append(metrics["density"])

    print("Ground Truth precision: " + str(ground_truth["precision"]))
    print("Ground Truth density: " + str(ground_truth["density"]))
    return ground_truth


def greedy_policy(df, arms):
    # If each arm hasn't been selected at least once, select the unselected arms first
    selected_arms = df['Selected_Arm'].unique()
    for arm in arms:
        if arm not in selected_arms:
            return arm  
    scores = df.groupby('Selected_Arm')['Reward'].mean()
    return scores.idxmax()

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

def run_ucb(real_features, gen_features_list, number_of_samples=20, metric_type="precision", mab_type="UCB", n_rounds=200, delta=0.05, seed=17):
    n_arms = len(gen_features_list)
    np.random.seed(seed)
    rewards=[]
    # Ensure each item in gen_features_list is a tensor, then shuffle
    for arm in range(n_arms):
        if isinstance(gen_features_list[arm], list):
            gen_features_list[arm] = torch.tensor(gen_features_list[arm])
        gen_features_list[arm] = torch.tensor(np.random.permutation(gen_features_list[arm].numpy()))

    num_samples_fully = gen_features_list[1].size(0)
    num_samples_gen_5 = gen_features_list[5].size(0)
    num_samples_gen_4 = gen_features_list[4].size(0)
    # Calculate 30% and 70% portions
    num_fully_30 = int(0.015 * num_samples_fully)
    num_gen_5_70 = int(0.985 * num_samples_gen_5)
    num_fully_40 = int(0.1 * num_samples_fully)
    num_gen_4_70 = int(0.9 * num_samples_gen_4)

    # Take 30% of `fully` and 70% of `gen_features_list[5]` for gen_features_list[5]
    gen_features_list[5] = torch.cat((gen_features_list[1][:num_fully_30], gen_features_list[5][:num_gen_5_70]), dim=0)

    # Take 70% of `gen_features_list[4]` and 30% of `fully` for gen_features_list[4]
    gen_features_list[4] = torch.cat((gen_features_list[4][:num_gen_4_70], gen_features_list[1][:num_fully_40]), dim=0)
    #density
    ground_truth=calculate_ground_truth(gen_features_list,metric_type)
    counts = np.zeros(n_arms)
    total_rewards = np.zeros(n_arms)
    total_regret_ucb = 0
    ucb_regret_history = []
    ucb_selected_arms = []
    cumulative_rewards = []
    mean_rewards = []
    instantaneous_regrets = []
    metric_differences = []
    # Specify the file path
    file_path = f'/research/d2/rshr/plappert/Masterthesis/test/ground_truth_{mab_type}_{metric_type}_afhq_{seed}.txt'  # Replace with your desired file path

    # Write ground_truth data to a text file
    with open(file_path, 'w') as file:
        file.write("Ground Truth Values:\n")
        for key, values in ground_truth.items():
            file.write(f"{key.capitalize()}:\n")
            file.write(", ".join(map(str, values)) + "\n")
    # Initialize cumulative metrics for each arm
    cumulative_metrics = np.zeros(n_arms)
    history = pd.DataFrame(columns=['Round', 'Selected_Arm', 'Reward'])
    ground_truth_value = max(ground_truth[metric_type])

    # Track the starting index for each arm to avoid duplicate image selection
    start_indices = np.zeros(n_arms, dtype=int)
    cumulative_gen_features = [[] for _ in range(n_arms)]
    images_picked_per_arm = {arm: 0 for arm in range(n_arms)}  # Dictionary to track number of images per arm

    for t in range(n_rounds):
        if mab_type == "UCB":
            arm = ucb_select_arm(history, n_arms, t + 1, delta)
        elif mab_type == "greedy":
            arm = greedy_policy(history[history['Round'] <= t], np.arange(n_arms))

        # Select the next set of images for the chosen arm
        gen_features = gen_features_list[arm]
        start_idx = start_indices[arm]
        end_idx = start_idx + number_of_samples

        # Ensure we don't exceed the available data
        if end_idx > len(gen_features):
            end_idx = len(gen_features)
        
        # Update the start index for the next round
        start_indices[arm] = end_idx

        # Get the subset of features for the current round
        gen_features_subset = gen_features[start_idx:end_idx]
        cumulative_gen_features[arm].extend(gen_features_subset)
        
        # Update the count of images picked for this arm
        images_picked_per_arm[arm] += len(gen_features_subset)
        
        # Stack the features into a 2D NumPy array with shape [num_samples, feature_dim]
        gen_features_array = np.vstack(cumulative_gen_features[arm])
        metrics = compute_prdc(real_features=real_features, fake_features=gen_features_array, nearest_k=5,metric=metric_type)
        reward = metrics[metric_type]
        # Update history with the selected arm and reward
        new_row = pd.DataFrame({'Round': [t + 1], 'Selected_Arm': [arm], 'Reward': [reward]})
        history = pd.concat([history, new_row], ignore_index=True)
        
        counts[arm] += 1
        total_rewards[arm] += reward
        
        # Calculate cumulative metrics and reward
        cumulative_metrics[arm] = ((counts[arm] - 1) * cumulative_metrics[arm] + reward) / counts[arm]
        cumulative_reward = cumulative_metrics[arm]

        # Calculate regret based on ground truth
        regret = ground_truth_value - reward
        total_regret_ucb += regret
        ucb_regret_history.append(total_regret_ucb)
        ucb_selected_arms.append(arm)
        rewards.append(reward)
        mean_reward = np.sum(total_rewards) / (t + 1)
        cumulative_rewards.append(cumulative_reward)
        mean_rewards.append(mean_reward)
        instantaneous_regrets.append(regret)
        
        # Calculate and store the difference from ground truth
        metric_difference = abs(ground_truth_value - cumulative_reward)
        metric_differences.append(metric_difference)

        # Debugging: Print intermediate results including number of images picked per arm
        print(f"Round: {t+1}, Selected Arm: {arm}, Reward ({metric_type}): {reward}, Ground Truth: {ground_truth_value}, Difference: {metric_difference}, Regret: {regret}, Total Regret: {total_regret_ucb}")
        print(f"Current number of images picked per arm: {images_picked_per_arm}")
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
        'Rewards':rewards,
        'Cumulative_Regret': ucb_regret_history,
        'Cumulative_Reward': cumulative_rewards,
        'Mean_Reward': mean_rewards,
        'Metric_Difference': metric_differences
    })

    return results_df

mab_type="UCB"
metric_type="precision"
for i in range(1, 11):  # Run the loop 20 times, numbered from 1 to 20

    results_epsilon_greedy = run_ucb(real_features, gen_features_list, number_of_samples=20, metric_type=metric_type, mab_type=mab_type, n_rounds=1500, delta=0.1,seed=i)
    results_filename = f'/research/d2/rshr/plappert/Masterthesis/precision_output/2_results_UCB_{metric_type}_{mab_type}_imagenet_run_{i}_realsetting.csv'
    results_epsilon_greedy.to_csv(results_filename, index=False)
    print(f"Results saved for iteration {i} to {results_filename}")
"""
metric_type="density"
for i in range(1, 11):  # Run the loop 20 times, numbered from 1 to 20

    results_epsilon_greedy = run_ucb(real_features, gen_features_list, number_of_samples=20, metric_type=metric_type, mab_type=mab_type, n_rounds=1500, delta=0.01,seed=i)
    results_filename = f'/research/d2/rshr/plappert/Masterthesis/precision_output/2_results_UCB_{metric_type}_{mab_type}_imagenet_run_{i}_testsetting.csv'
    results_epsilon_greedy.to_csv(results_filename, index=False)
    print(f"Results saved for iteration {i} to {results_filename}")

mab_type="greedy"
metric_type="precision"
for i in range(1, 11):  # Run the loop 20 times, numbered from 1 to 20

    results_epsilon_greedy = run_ucb(real_features, gen_features_list, number_of_samples=20, metric_type=metric_type, mab_type=mab_type, n_rounds=1500, delta=0.01,seed=i)
    results_filename = f'/research/d2/rshr/plappert/Masterthesis/precision_output/2_results_UCB_{metric_type}_{mab_type}_imagenet_run_{i}_realsetting.csv'
    results_epsilon_greedy.to_csv(results_filename, index=False)
    print(f"Results saved for iteration {i} to {results_filename}")

metric_type="density"
for i in range(1, 11):  # Run the loop 20 times, numbered from 1 to 20

    results_epsilon_greedy = run_ucb(real_features, gen_features_list, number_of_samples=20, metric_type=metric_type, mab_type=mab_type, n_rounds=1500, delta=0.01,seed=i)
    results_filename = f'/research/d2/rshr/plappert/Masterthesis/precision_output/2_results_UCB_{metric_type}_{mab_type}_imagenet_run_{i}_testsetting.csv'
    results_epsilon_greedy.to_csv(results_filename, index=False)
    print(f"Results saved for iteration {i} to {results_filename}")
"""
