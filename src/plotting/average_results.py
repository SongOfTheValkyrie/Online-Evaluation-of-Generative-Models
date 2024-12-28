# data_aggregation.py
import os
import pandas as pd
import numpy as np

# Parameters
n_runs = 4  # Adjust if more runs are available
n_rounds = 1500
optimal_arm = 0
metric_type="stream_F"
algo_type="UCB"
dataset="sky"
#folder_path=f'/research/d2/rshr/plappert/Masterthesis/precision_output/2_results_real_UCB_precision_ffhq_run_1_realsetting.csv'
#folder_path = '/research/d2/rshr/plappert/Masterthesis/video_output/results_stream_C_UCF101_run_1_UCB.csv'
folder_path = f'/research/d2/rshr/plappert/Masterthesis/video_output/results_UCB_{metric_type}_{algo_type}_{dataset}'
corrected_csv_filename = f'/research/d2/rshr/plappert/Masterthesis/test/{algo_type}_averaged_{dataset}_{metric_type}_testsetting_1.csv'
#corrected_csv_filename=f'/research/d2/rshr/plappert/Masterthesis/test/0_precision_real_ffhq.csv'
# Initialize list to store data
all_results = []
all_optimal_pick_ratios_ucb = []  # Store optimal pick ratios for each run

# Function to calculate the optimal pick ratio
def calculate_optimal_pick_ratio(selected_arms, optimal_arm, n_rounds):
    optimal_selections_ucb = [1 if arm == optimal_arm else 0 for arm in selected_arms]
    cumulative_optimal_selections_ucb = np.cumsum(optimal_selections_ucb)
    optimal_pick_ratio_ucb = cumulative_optimal_selections_ucb / np.arange(1, n_rounds + 1)
    return optimal_pick_ratio_ucb

# Load data from each run
for i in range(1, n_runs + 1):
    results_filename = os.path.join(f'{folder_path}_run_{i}.csv')#
    if os.path.exists(results_filename):
        df = pd.read_csv(results_filename)
        
        # Truncate to the first n_rounds rows
        df = df.head(n_rounds)
        
        all_results.append(df)
        
        # Calculate the optimal pick ratio for this run, truncated to n_rounds
        optimal_pick_ratio_ucb = calculate_optimal_pick_ratio(df['Selected_Arm'].values, optimal_arm, n_rounds)
        all_optimal_pick_ratios_ucb.append(optimal_pick_ratio_ucb)
        
        print(f"Run {i} loaded and optimal pick ratio calculated.")
    else:
        print(f"File {results_filename} does not exist. Skipping this run.")


# Calculate averages and variances for other metrics and the optimal pick ratio
if len(all_results) > 0:
    avg_cumulative_regret_ucb = np.mean([df['Cumulative_Regret'].values for df in all_results], axis=0)
    var_cumulative_regret_ucb = np.std([df['Cumulative_Regret'].values for df in all_results], axis=0)
    
    avg_cumulative_reward_ucb = np.mean([df['Cumulative_Reward'].values for df in all_results], axis=0)
    var_cumulative_reward_ucb = np.std([df['Cumulative_Reward'].values for df in all_results], axis=0)
    
    avg_mean_reward_ucb = np.mean([df['Mean_Reward'].values for df in all_results], axis=0)
    var_mean_reward_ucb = np.std([df['Mean_Reward'].values for df in all_results], axis=0)
    
    # Calculate the average and variance of the optimal pick ratios
    avg_optimal_pick_ratio_ucb = np.mean(all_optimal_pick_ratios_ucb, axis=0)
    var_optimal_pick_ratio_ucb = np.std(all_optimal_pick_ratios_ucb, axis=0)
    
    # Debugging print statements to ensure values are correct
    print(f"avg_cumulative_regret (first 10): {avg_cumulative_regret_ucb[:10]}")
    print(f"var_cumulative_regret (first 10): {var_cumulative_regret_ucb[:10]}")
    print(f"avg_optimal_pick_ratio (first 10): {avg_optimal_pick_ratio_ucb[:10]}")
    print(f"var_optimal_pick_ratio (first 10): {var_optimal_pick_ratio_ucb[:10]}")
    
    # Save the averages and variances to a new DataFrame
    results_summary = pd.DataFrame({
        'Round': np.arange(1, n_rounds + 1),
        'Avg_Cumulative_Regret_UCB': avg_cumulative_regret_ucb,
        'Var_Cumulative_Regret_UCB': var_cumulative_regret_ucb,
        'Avg_Cumulative_Reward_UCB': avg_cumulative_reward_ucb,
        'Var_Cumulative_Reward_UCB': var_cumulative_reward_ucb,
        'Avg_Mean_Reward_UCB': avg_mean_reward_ucb,
        'Var_Mean_Reward_UCB': var_mean_reward_ucb,
        'Avg_Optimal_Pick_Ratio_UCB': avg_optimal_pick_ratio_ucb,
        'Var_Optimal_Pick_Ratio_UCB': var_optimal_pick_ratio_ucb
    })

    # Save to CSV
    results_summary.to_csv(corrected_csv_filename, index=False)
    print(f"Saved aggregated results with optimal pick ratio to {corrected_csv_filename}")

