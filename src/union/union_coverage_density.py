import numpy as np
import pandas as pd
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
import torch

device = torch.device("cuda")  # This will select cuda:0 by default if multiple GPUs are available
print(device)

# Paths to your directories for real and generated images
generated_image_dirs = [
    '/fastdata/vimb11/AFHQ/trunc_1',
    '/fastdata/vimb11/AFHQ/trunc_0.4',
    '/fastdata/vimb11/AFHQ/trunc_0.1',
    '/fastdata/vimb11/AFHQ/trunc_0.4',
    '/fastdata/vimb11/AFHQ/trunc_0.2',
    '/fastdata/vimb11/AFHQ/trunc_0.0'
]
# Directory to save the plots
save_dir = "/visinf/home/vimb11/masterthesis/Masterthesis/output/"

# Paths to your directories for real images
real_images_paths = [
    '/fastdata/vimb11/AFHQ/afhq/train/dog',
    '/fastdata/vimb11/AFHQ/afhq/train/cat',
    '/fastdata/vimb11/AFHQ/afhq/train/wild'
]

# Load the saved feature files
real_features = torch.load('/research/d2/rshr/plappert/features/afhq/real_features_afhq.pt')
gen_features_list = [
    torch.load('/research/d2/rshr/plappert/features/afhq/union/gen_features_afhq_blurred0.pt'),
    torch.load('/research/d2/rshr/plappert/features/afhq/union/gen_features_afhq_blurred1.pt'),
    torch.load('/research/d2/rshr/plappert/features/afhq/union/gen_features_afhq_blurred2.pt'),
    torch.load('/research/d2/rshr/plappert/features/afhq/union/gen_features_afhq_blurred3.pt'),
    torch.load('/research/d2/rshr/plappert/features/afhq/union/gen_features_afhq_blurred4.pt'),
    torch.load('/research/d2/rshr/plappert/features/afhq/union/gen_features_afhq_blurred5.pt')
]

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


def calculate_ground_truth(real_features, gen_features_list_filtered, alpha=0.25, k=5):
    ground_truth = {"precision": [], "density": [], "coverage": []}
    
    # Calculate precision and density
    for gen_features in gen_features_list_filtered:
        metrics = compute_prdc(real_features, gen_features, 5, "density")
        ground_truth["density"].append(metrics["density"])

    # Calculate coverage
    for gen_features in gen_features_list_filtered:
        coverage, _ = compute_coverage(real_features, gen_features, k)
        ground_truth["coverage"].append(coverage)

    print("Ground Truth density (pre-normalization):", ground_truth["density"])
    print("Ground Truth coverage (pre-normalization):", ground_truth["coverage"])

    # Normalize ground truth values for coverage and density to [0, 1]
    ground_truth["coverage"] = (np.array(ground_truth["coverage"]) - np.min(ground_truth["coverage"])) / (np.max(ground_truth["coverage"]) - np.min(ground_truth["coverage"]))
    ground_truth["density"] = (np.array(ground_truth["density"]) - np.min(ground_truth["density"])) / (np.max(ground_truth["density"]) - np.min(ground_truth["density"]))

    print("Ground Truth density (normalized):", ground_truth["density"])
    print("Ground Truth coverage (normalized):", ground_truth["coverage"])
    # Combine normalized scores
    combined_score = alpha * ground_truth["coverage"] + (1 - alpha) * ground_truth["density"]
    print("Combined score:", combined_score)
    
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

def compute_prdc(real_features, fake_features, nearest_k,metric="density"):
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
        coverage_ucb_value = ucb_coverage(counts, t_samples, coverage_data, real_features, r_X_i, i)
        coverage_ucb_values[i] = coverage_ucb_value  # Store pure coverage UCB value
        
        # Calculate the UCB value for density
        density_ucb_value = ucb_density(df, counts, i)
        density_ucb_values[i] = density_ucb_value  # Store pure density UCB value
        # Combine both UCB values based on alpha
    print("Density UCB values pre: ", density_ucb_values)
    print("Coverage UCB values pre: ", coverage_ucb_values)
    # Normalize UCB values before combining
    # Normalize to [0, 1]
    coverage_ucb_values = (coverage_ucb_values - np.min(coverage_ucb_values)) / (np.max(coverage_ucb_values) - np.min(coverage_ucb_values))
    density_ucb_values = (density_ucb_values - np.min(density_ucb_values)) / (np.max(density_ucb_values) - np.min(density_ucb_values))



    # Combine both UCB values based on alpha
    for i in range(n_arms):
        ucb_values[i] = alpha * coverage_ucb_values[i] + (1 - alpha) * density_ucb_values[i]

    # Print UCB values for both coverage and density separately
    print("Coverage UCB values: ", coverage_ucb_values)
    print("Density UCB values: ", density_ucb_values)
    print("Combined UCB values (with alpha): ", ucb_values)

    # Show what arm would have been picked if we only used coverage or density
    best_coverage_arm = np.argmax(coverage_ucb_values)
    best_density_arm = np.argmax(density_ucb_values)
    
    print(f"Arm selected using only coverage UCB: {best_coverage_arm}")
    print(f"Arm selected using only density UCB: {best_density_arm}")
    print(f"Arm selected: {np.argmax(ucb_values)}")

    # Return the arm based on the combined UCB values, and the best arms for coverage and density
    return np.argmax(ucb_values), best_coverage_arm, best_density_arm




def density_calculations(history,ground_truth,t,arm,counts,total_rewards,cumulative_metrics,real_features, cumulative_gen_features_array, nearest_k,metric_type):
 
    metrics = compute_prdc(real_features, cumulative_gen_features_array, nearest_k,metric_type)
    density=metrics[metric_type] 
    reward = (density - np.min(ground_truth[metric_type])) / (np.max(ground_truth[metric_type]) - np.min(ground_truth[metric_type]))
    # Update counts and total rewards
    counts[arm] += 1
    total_rewards[arm] += reward

    cumulative_metrics[arm] = ((counts[arm] - 1) * cumulative_metrics[arm] + reward) / counts[arm]
    cumulative_reward = cumulative_metrics[arm]

    # Calculate regret based on ground truth
    regret = max(ground_truth[metric_type]) - reward
    if not history.empty:
        history = pd.concat([history, pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})], ignore_index=True)
    else:
        history = pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [reward]})
    return history,cumulative_reward, reward, regret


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

def run_ucb(real_features, gen_features_list, n_rounds=100, alpha=0.25, M=400, number_of_samples=20):
    n_arms = len(gen_features_list)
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
    history_coverage = pd.DataFrame(columns=['Round', 'Selected_Arm', 'Reward'])
    history_density = pd.DataFrame(columns=['Round', 'Selected_Arm', 'Reward'])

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
        arm, best_coverage_arm, best_density_arm = combined_ucb_select_arm(counts, total_samples_per_arm, cumulative_gen_features, None, real_features, real_nearest_neighbour_distances, history_density, alpha, n_arms)

        best_coverage_arms.append(best_coverage_arm)
        best_density_arms.append(best_density_arm)
    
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
        coverage = (coverage - (np.min(ground_truth["coverage"]))) / (np.max(ground_truth["coverage"]) - np.min(ground_truth["coverage"]))
        history_density,density_cumulative_reward, density_reward, density_regret = density_calculations(history_density,ground_truth,t,arm,counts,total_density,cumulative_metrics_density,real_features, cumulative_gen_features_array,5,"density")

        print("density_cumulative_reward ",density_cumulative_reward)
        radius = np.random.choice(radii)

        if not history_coverage.empty:
            history_coverage = pd.concat([history_coverage, pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [coverage]})], ignore_index=True)
        else:
            history_coverage = pd.DataFrame({'Round': [t], 'Selected_Arm': [arm], 'Reward': [coverage]})

        counts[arm] += 1
        total_coverage[arm] += coverage

        cumulative_metrics_coverage[arm] = ((counts[arm] - 1) * cumulative_metrics_coverage[arm] + coverage) / counts[arm]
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

        print(f"Coverage Round: {t+1}, Selected Arm: {arm}, Total Samples: {total_samples_per_arm}, Cumulative Coverage: {coverage}, Reward (coverage): {coverage}, Expected Coverage: {expected_coverage},  Regret: {regret_coverage}, Total Regret: {total_regret_ucb_coverage}, Radius: {radius}")

        # Track cumulative rewards, regrets, and metric differences for density
        total_regret_ucb_density += density_regret
        ucb_regret_history_density.append(total_regret_ucb_density)
        cumulative_rewards_density.append(density_cumulative_reward)
        mean_rewards_density.append(np.sum(total_rewards_density) / (t + 1))
        instantaneous_regrets_density.append(density_regret)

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
        'Cumulative_Regret_Density': ucb_regret_history_density,
        'Cumulative_Reward_Density': cumulative_rewards_density,
        'Mean_Reward_Coverage': mean_rewards_coverage,
        'Mean_Reward_Density': mean_rewards_density,
    })

    return results_df

alpha=0.25
ground_truth = calculate_ground_truth(real_features, gen_features_list,alpha)
results_df = run_ucb(real_features, gen_features_list, n_rounds=1500,alpha=alpha)
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_df], axis=1)
combined_df.to_csv(f'/research/d2/rshr/plappert/Masterthesis/union/union_alpha={alpha}_0.csv', index=False)
print("CSV saved successfully!")

alpha=0.5
ground_truth = calculate_ground_truth(real_features, gen_features_list,alpha)
results_df = run_ucb(real_features, gen_features_list, n_rounds=1500,alpha=alpha)
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_df], axis=1)
combined_df.to_csv(f'/research/d2/rshr/plappert/Masterthesis/union/union_alpha={alpha}_0.csv', index=False)
print("CSV saved successfully!")

alpha=0.75
ground_truth = calculate_ground_truth(real_features, gen_features_list,alpha)
results_df = run_ucb(real_features, gen_features_list, n_rounds=1500,alpha=alpha)
ground_truth_df = pd.DataFrame(ground_truth, columns=['Ground_Truth'])
combined_df = pd.concat([ground_truth_df, results_df], axis=1)
combined_df.to_csv(f'/research/d2/rshr/plappert/Masterthesis/union/union_alpha={alpha}_0.csv', index=False)
print("CSV saved successfully!")
