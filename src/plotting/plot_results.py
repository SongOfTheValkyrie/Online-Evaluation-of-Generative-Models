# plot_results.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Ensure matplotlib can cache
os.environ['MPLCONFIGDIR'] = '/tmp/.matplotlib'

# Parameters
optimal_arm = 0
n_rounds = 1500
metric_type = 'STREAM-F'
eval_type_data = 'sky'
eval_type = 'stream_F'
savefig = f'/research/d2/rshr/plappert/Masterthesis/test/ucb_average_{eval_type}_{eval_type_data}_testsetting.pdf'

# Load aggregated UCB and Greedy results
#results_ucb = pd.read_csv(f'/research/d2/rshr/plappert/Masterthesis/test/0_precision_real_ffhq.csv')
results_ucb = pd.read_csv(f'/research/d2/rshr/plappert/Masterthesis/test/UCB_averaged_{eval_type_data}_{eval_type}_testsetting_1.csv')
results_greedy = pd.read_csv(f'/research/d2/rshr/plappert/Masterthesis/test/greedy_averaged_{eval_type_data}_{eval_type}_testsetting_1.csv')

# Extract cumulative regret, selected arms, and mean rewards
ucb_regret = results_ucb['Avg_Cumulative_Regret_UCB']
greedy_regret = results_greedy['Avg_Cumulative_Regret_UCB']
ucb_mean_reward = results_ucb['Avg_Mean_Reward_UCB']
greedy_mean_reward = results_greedy['Avg_Mean_Reward_UCB']

# Variance columns for fill-between plotting
var_cumulative_regret_ucb = results_ucb['Var_Cumulative_Regret_UCB']
var_cumulative_regret_greedy = results_greedy['Var_Cumulative_Regret_UCB']
var_mean_reward_ucb = results_ucb['Var_Mean_Reward_UCB']
var_mean_reward_greedy = results_greedy['Var_Mean_Reward_UCB']

# Optimal pick ratios
ucb_optimal_pick_ratio = results_ucb['Avg_Optimal_Pick_Ratio_UCB']
var_optimal_pick_ratio_ucb = results_ucb['Var_Optimal_Pick_Ratio_UCB']

greedy_optimal_pick_ratio = results_greedy['Avg_Optimal_Pick_Ratio_UCB']  # Assuming similar column for Greedy results
var_optimal_pick_ratio_greedy = results_greedy['Var_Optimal_Pick_Ratio_UCB']  # Assuming similar column for Greedy results

# Set font sizes and styling
SMALL_SIZE, MEDIUM_SIZE, BIGGER_SIZE, LEGEND_SIZE = 20, 22, 22, 22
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
marker_interval = 200

# ---- Plot 1: Cumulative Regret ----
axes[0].plot(range(n_rounds), ucb_regret[:n_rounds], label=f'{metric_type}-UCB', color='red', linewidth=1)
axes[0].plot(range(0, n_rounds, marker_interval), ucb_regret[:n_rounds:marker_interval], 'D', color='red')
axes[0].fill_between(range(n_rounds), ucb_regret - var_cumulative_regret_ucb,
                     ucb_regret + var_cumulative_regret_ucb, color='pink', alpha=0.9)

axes[0].plot(range(n_rounds), greedy_regret[:n_rounds], label='Greedy', color='green', linewidth=1)
axes[0].plot(range(0, n_rounds, marker_interval), greedy_regret[:n_rounds:marker_interval], 's', color='green')
axes[0].fill_between(range(n_rounds), greedy_regret - var_cumulative_regret_greedy,
                     greedy_regret + var_cumulative_regret_greedy, color='lightgreen', alpha=0.4)

axes[0].set_xlabel('Step')
axes[0].set_ylabel('Total Regret')
axes[0].legend(loc='best')
axes[0].set_xticks(range(0, n_rounds + 1, 300))  # Set x-ticks for every 100 steps
axes[0].set_xlim([0, n_rounds])
axes[0].set_title('Total Regret')

# ---- Plot 2: Average Reward ----
axes[1].plot(range(n_rounds), ucb_mean_reward[:n_rounds], label=f'{metric_type}-UCB', color='red', linewidth=1)
axes[1].plot(range(0, n_rounds, marker_interval), ucb_mean_reward[:n_rounds:marker_interval], 'D', color='red')
axes[1].fill_between(range(n_rounds), ucb_mean_reward - var_mean_reward_ucb,
                     ucb_mean_reward + var_mean_reward_ucb, color='pink', alpha=0.9)

axes[1].plot(range(n_rounds), greedy_mean_reward[:n_rounds], label='Greedy', color='green', linewidth=1)
axes[1].plot(range(0, n_rounds, marker_interval), greedy_mean_reward[:n_rounds:marker_interval], 's', color='green')
axes[1].fill_between(range(n_rounds), greedy_mean_reward - var_mean_reward_greedy,
                     greedy_mean_reward + var_mean_reward_greedy, color='lightgreen', alpha=0.4)

axes[1].set_xlabel('Step')
axes[1].set_ylabel('Average Reward')
axes[1].legend(loc='best')
axes[1].set_xticks(range(0, n_rounds + 1, 300))  # Set x-ticks for every 100 steps
axes[1].set_xlim([0, n_rounds])
axes[1].set_title('Average Reward')

# ---- Plot 3: Optimal Arm Pick Ratio ----
axes[2].plot(range(n_rounds), ucb_optimal_pick_ratio[:n_rounds], label=f'{metric_type}-UCB', color='red', linewidth=1)
axes[2].plot(range(0, n_rounds, marker_interval), ucb_optimal_pick_ratio[:n_rounds:marker_interval], 'D', color='red')
axes[2].fill_between(range(n_rounds), ucb_optimal_pick_ratio - var_optimal_pick_ratio_ucb,
                     ucb_optimal_pick_ratio + var_optimal_pick_ratio_ucb, color='pink', alpha=0.9)

axes[2].plot(range(n_rounds), greedy_optimal_pick_ratio[:n_rounds], label='Greedy', color='green', linewidth=1)
axes[2].plot(range(0, n_rounds, marker_interval), greedy_optimal_pick_ratio[:n_rounds:marker_interval], 's', color='green')
axes[2].fill_between(range(n_rounds), greedy_optimal_pick_ratio - var_optimal_pick_ratio_greedy,
                     greedy_optimal_pick_ratio + var_optimal_pick_ratio_greedy, color='lightgreen', alpha=0.4)

axes[2].set_xlabel('Step')
axes[2].set_ylabel('Optimal Arm Pick Ratio')
axes[2].legend(loc='best')
axes[2].set_xticks(range(0, n_rounds + 1, 300))  # Set x-ticks for every 100 steps
axes[2].set_xlim([0, n_rounds])
axes[2].set_title('Optimal Arm Pick Ratio')

plt.tight_layout()
plt.savefig(savefig, dpi=300, bbox_inches='tight')
plt.show()
