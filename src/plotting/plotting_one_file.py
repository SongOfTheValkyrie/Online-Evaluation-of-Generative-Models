# plot_results.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Ensure matplotlib can cache
os.environ['MPLCONFIGDIR'] = '/tmp/.matplotlib'

# Parameters
optimal_arm = 0
n_rounds = 1000
metric_type = 'Precision'
eval_type_data = 'ffhq'
eval_type = 'precision'
savefig = f'/research/d2/rshr/plappert/Masterthesis/plots/ucb_real_average_{eval_type}_{eval_type_data}.pdf'

# Load aggregated UCB results
results_ucb = pd.read_csv(f'/research/d2/rshr/plappert/Masterthesis/averaged/averaged_real_results_{eval_type}_{eval_type_data}.csv')

# Extract cumulative regret, mean rewards, and optimal pick ratios
ucb_regret = results_ucb['Avg_Cumulative_Regret_UCB']
ucb_mean_reward = results_ucb['Avg_Mean_Reward_UCB']
ucb_optimal_pick_ratio = results_ucb['Avg_Optimal_Pick_Ratio_UCB']

# Variance columns for fill-between plotting
var_cumulative_regret_ucb = results_ucb['Var_Cumulative_Regret_UCB']
var_mean_reward_ucb = results_ucb['Var_Mean_Reward_UCB']
var_optimal_pick_ratio_ucb = results_ucb['Var_Optimal_Pick_Ratio_UCB']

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
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
marker_interval = 50

# ---- Plot 1: Cumulative Regret ----
axes[0].plot(range(n_rounds), ucb_regret[:n_rounds], label=f'{metric_type}-UCB', color='red', linewidth=1)
axes[0].plot(range(0, n_rounds, marker_interval), ucb_regret[:n_rounds:marker_interval], 'D', color='red')
axes[0].fill_between(range(n_rounds), ucb_regret - var_cumulative_regret_ucb,
                     ucb_regret + var_cumulative_regret_ucb, color='pink', alpha=0.9)

axes[0].set_xlabel('Step')
axes[0].set_ylabel('Total Regret')
axes[0].legend(loc='best')
axes[0].set_xticks(range(0, n_rounds + 1, 200))  # Set x-ticks for every 100 steps
axes[0].set_xlim([0, n_rounds])
axes[0].set_title('Total Regret')

# ---- Plot 2: Average Reward ----
axes[1].plot(range(n_rounds), ucb_mean_reward[:n_rounds], label=f'{metric_type}-UCB', color='red', linewidth=1)
axes[1].plot(range(0, n_rounds, marker_interval), ucb_mean_reward[:n_rounds:marker_interval], 'D', color='red')
axes[1].fill_between(range(n_rounds), ucb_mean_reward - var_mean_reward_ucb,
                     ucb_mean_reward + var_mean_reward_ucb, color='pink', alpha=0.9)

axes[1].set_xlabel('Step')
axes[1].set_ylabel('Average Reward')
axes[1].legend(loc='best')
axes[1].set_xticks(range(0, n_rounds + 1, 200))  # Set x-ticks for every 100 steps
axes[1].set_xlim([0, n_rounds])
axes[1].set_title('Average Reward')

# ---- Plot 3: Optimal Arm Pick Ratio ----
axes[2].plot(range(n_rounds), ucb_optimal_pick_ratio[:n_rounds], label=f'{metric_type}-UCB', color='red', linewidth=1)
axes[2].plot(range(0, n_rounds, marker_interval), ucb_optimal_pick_ratio[:n_rounds:marker_interval], 'D', color='red')
axes[2].fill_between(range(n_rounds), ucb_optimal_pick_ratio - var_optimal_pick_ratio_ucb,
                     ucb_optimal_pick_ratio + var_optimal_pick_ratio_ucb, color='pink', alpha=0.9)

axes[2].set_xlabel('Step')
axes[2].set_ylabel('Optimal Arm Pick Ratio')
axes[2].legend(loc='best')
axes[2].set_xticks(range(0, n_rounds + 1, 200))  # Set x-ticks for every 100 steps
axes[2].set_xlim([0, n_rounds])
axes[2].set_title('Optimal Arm Pick Ratio')

plt.tight_layout()
plt.savefig(savefig, dpi=300, bbox_inches='tight')
print("saved",savefig)
plt.show()
