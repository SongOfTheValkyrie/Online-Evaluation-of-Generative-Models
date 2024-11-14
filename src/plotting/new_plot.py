import os
import pandas as pd
import matplotlib.pyplot as plt

# Ensure matplotlib can cache
os.environ['MPLCONFIGDIR'] = '/tmp/.matplotlib'

# Parameters
n_rounds = 100
correct_arm = 5  # The correct arm for calculating the optimal arm ratio
metric_type = 'Precision'
dataset_1 = 'ffhq'
savefig = f'/research/d2/rshr/plappert/Masterthesis/test/ucb_comparison_{metric_type}_{dataset_1}.pdf'

# Load raw UCB results from both datasets
results_1 = pd.read_csv(f'/research/d2/rshr/plappert/Masterthesis/test/greedy_results_precision_afhq_run_5001_1.csv')
results_2 = pd.read_csv(f'/research/d2/rshr/plappert/Masterthesis/test/results_density_afhq_run_5001_1.csv')

# Extract relevant columns for the first dataset
selected_arms_1 = results_1['Selected_Arm']
mean_reward_1 = results_1['Mean_Reward']
regret_1 = results_1['Cumulative_Regret']

# Extract relevant columns for the second dataset
selected_arms_2 = results_2['Selected_Arm']
mean_reward_2 = results_2['Mean_Reward']
regret_2 = results_2['Cumulative_Regret']

# Calculate optimal arm pick ratio for both datasets
def calculate_optimal_pick_ratio(selected_arms, correct_arm, n_rounds):
    optimal_selections = [1 if arm == correct_arm else 0 for arm in selected_arms[:n_rounds]]
    cumulative_optimal_selections = pd.Series(optimal_selections).cumsum()
    return cumulative_optimal_selections / pd.Series(range(1, n_rounds + 1))

optimal_pick_ratio_1 = calculate_optimal_pick_ratio(selected_arms_1, correct_arm, n_rounds)
optimal_pick_ratio_2 = calculate_optimal_pick_ratio(selected_arms_2, correct_arm, n_rounds)

# Set font sizes and styling
SMALL_SIZE, MEDIUM_SIZE, BIGGER_SIZE, LEGEND_SIZE = 22, 24, 26, 24
plt.rc('font', size=SMALL_SIZE)
plt.rc('axes', titlesize=SMALL_SIZE)
plt.rc('axes', labelsize=MEDIUM_SIZE)
plt.rc('xtick', labelsize=SMALL_SIZE)
plt.rc('ytick', labelsize=SMALL_SIZE)
plt.rc('legend', fontsize=LEGEND_SIZE)
plt.rc('figure', titlesize=BIGGER_SIZE)
plt.rc('lines', linewidth=2.5)

# Plotting
fig, axes = plt.subplots(1, 4, figsize=(24, 6))  # Adjust for 4 subplots
marker_interval = 50

# ---- Plot 1: Cumulative Regret ----
axes[0].plot(range(n_rounds), regret_1[:n_rounds], label=f'{dataset_1} - {metric_type} UCB', color='blue', linewidth=1)
axes[0].plot(range(0, n_rounds, marker_interval), regret_1[:n_rounds:marker_interval], 'D', color='blue')
axes[0].plot(range(n_rounds), regret_2[:n_rounds], label=f'{dataset_1} - {metric_type} UCB', color='red', linewidth=1)
axes[0].plot(range(0, n_rounds, marker_interval), regret_2[:n_rounds:marker_interval], 's', color='red')
axes[0].set_xlabel('Rounds')
axes[0].set_ylabel('Cumulative Regret')
axes[0].legend(loc='best')
axes[0].set_xticks(range(0, n_rounds + 1, 200))
axes[0].set_xlim([0, n_rounds])
axes[0].set_title('Cumulative Regret')

# ---- Plot 2: Average Reward ----
axes[1].plot(range(n_rounds), mean_reward_1[:n_rounds], label=f'{dataset_1} - {metric_type} UCB', color='blue', linewidth=1)
axes[1].plot(range(0, n_rounds, marker_interval), mean_reward_1[:n_rounds:marker_interval], 'D', color='blue')
axes[1].plot(range(n_rounds), mean_reward_2[:n_rounds], label=f'{dataset_1} - {metric_type} UCB', color='red', linewidth=1)
axes[1].plot(range(0, n_rounds, marker_interval), mean_reward_2[:n_rounds:marker_interval], 's', color='red')
axes[1].set_xlabel('Rounds')
axes[1].set_ylabel('Mean Reward')
axes[1].legend(loc='best')
axes[1].set_xticks(range(0, n_rounds + 1, 200))
axes[1].set_xlim([0, n_rounds])
axes[1].set_title('Mean Reward')

# ---- Plot 3: Metric Difference ----
axes[2].plot(range(n_rounds), regret_1[:n_rounds], label=f'{dataset_1} - {metric_type} Difference', color='blue', linewidth=1)
axes[2].plot(range(0, n_rounds, marker_interval), regret_1[:n_rounds:marker_interval], 'D', color='blue')
axes[2].plot(range(n_rounds), regret_2[:n_rounds], label=f'{dataset_1} - {metric_type} Difference', color='red', linewidth=1)
axes[2].plot(range(0, n_rounds, marker_interval), regret_2[:n_rounds:marker_interval], 's', color='red')
axes[2].set_xlabel('Rounds')
axes[2].set_ylabel(f'{metric_type.capitalize()} Difference')
axes[2].legend(loc='best')
axes[2].set_xticks(range(0, n_rounds + 1, 200))
axes[2].set_xlim([0, n_rounds])
axes[2].set_title(f'{metric_type.capitalize()} Difference')

# ---- Plot 4: Optimal Arm Pick Ratio ----
axes[3].plot(range(n_rounds), optimal_pick_ratio_1, label=f'{dataset_1} - Optimal Arm Ratio', color='blue', linewidth=1)
axes[3].plot(range(0, n_rounds, marker_interval), optimal_pick_ratio_1[::marker_interval], 'D', color='blue')
axes[3].plot(range(n_rounds), optimal_pick_ratio_2, label=f'{dataset_1} - Optimal Arm Ratio', color='red', linewidth=1)
axes[3].plot(range(0, n_rounds, marker_interval), optimal_pick_ratio_2[::marker_interval], 's', color='red')
axes[3].set_xlabel('Rounds')
axes[3].set_ylabel('Optimal Arm Pick Ratio')
axes[3].legend(loc='best')
axes[3].set_xticks(range(0, n_rounds + 1, 200))
axes[3].set_xlim([0, n_rounds])
axes[3].set_title('Optimal Arm Pick Ratio')

plt.tight_layout()
plt.savefig(savefig, dpi=300, bbox_inches='tight')
print(f"Saved plot as {savefig}")
plt.show()
