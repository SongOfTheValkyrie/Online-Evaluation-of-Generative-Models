import pandas as pd
import numpy as np
import os

# Constants
n_arms = 6

# Input and output directories
input_dir = "/research/d2/rshr/plappert/Masterthesis/video_output"
output_dir = "/research/d2/rshr/plappert/Masterthesis/calculated_greedy"

# Ensure the output directory exists
os.makedirs(output_dir, exist_ok=True)
metric_type="stream_F"
algo_type="greedy"
dataset="sky"
# Generate file paths for runs 1 through 10
file_paths = [
    f"{input_dir}/results_UCB_{metric_type}_{algo_type}_{dataset}_run_{i}.csv"
    for i in range(1, 11)
]

# Loop through each file path
for file_path in file_paths:
    # Load the CSV file
    data = pd.read_csv(file_path)
    
    # Extract information from the last line of original data
    last_line = data.tail(1)
    selected_arm = int(last_line['Selected_Arm'].values[0])
    
    print(f"Selected Arm: {selected_arm}")
    current_round = int(last_line['Round'].values[0])
    cumulative_reward = last_line['Cumulative_Reward'].values[0]  # Initialize from last line
    total_regret_ucb = last_line['Cumulative_Regret'].values[0]
    mean_reward = last_line['Mean_Reward'].values[0]
    total_rewards = cumulative_reward 
    if current_round > 0:
        previous_line = data.iloc[-2]
        cumulative_reward_previous = previous_line['Cumulative_Reward']
        
        # Retrieve counts up to the last round for the selected arm
        counts_last_arm = data['Selected_Arm'].value_counts().get(selected_arm, 0)
        
        # Calculate reward using the derived formula
        reward = cumulative_reward * counts_last_arm - (counts_last_arm - 1) * cumulative_reward_previous
        total_regret_ucb_previous = previous_line['Cumulative_Regret']
        regret_last = total_regret_ucb - total_regret_ucb_previous
        ground_truth_value = regret_last + reward        

    print(ground_truth_value)
    print(reward)

    # Initialize necessary variables for this file
    counts = np.zeros(n_arms)
    total_coverage = np.zeros(n_arms)
    cumulative_metrics = np.zeros(n_arms)
    cumulative_rewards = []
    mean_rewards = []
    rewards = []
    ucb_regret_history = []

    counts_last_arm = data['Selected_Arm'].value_counts().get(selected_arm, 0)

    # Populate counts and total_coverage based on historical data
    counts[selected_arm] = counts_last_arm
    
    # Assume you have the mean_reward from the last round and the last round number (t)
    mean_reward_last_round = last_line['Mean_Reward'].values[0]  # Mean_Reward from the last line
    t_last_round = int(last_line['Round'].values[0])  # Last round number

    # Calculate total_rewards based on the mean_reward and last round number
    total_coverage[selected_arm] =mean_reward_last_round * (t_last_round + 1)

    print(f"Calculated total_rewards: {total_rewards}")

    # Simulate the next 1800 rounds and store results
    for t in range(current_round + 1, current_round + 1801):
        counts[selected_arm] += 1
        total_coverage[selected_arm] += reward
        
        # Calculate cumulative metrics for the selected arm
        cumulative_metrics[selected_arm] = ((counts[selected_arm] - 1) * cumulative_metrics[selected_arm] + reward) / counts[selected_arm]
        cumulative_reward = cumulative_metrics[selected_arm]  # Update cumulative_reward correctly
        rewards.append(reward)
        cumulative_rewards.append(cumulative_reward)
        mean_reward = np.sum(total_coverage) / (t + 1)
        mean_rewards.append(mean_reward)

        # Calculate regret and update total_regret_ucb
        regret = ground_truth_value - reward
        total_regret_ucb += regret
        ucb_regret_history.append(total_regret_ucb)

    # Prepare the new calculated data as a DataFrame
    new_data = pd.DataFrame({
        'Round': range(current_round + 1, current_round + 1801),
        'Selected_Arm': selected_arm,
        'Rewards':reward,
        'Cumulative_Regret': ucb_regret_history,
        'Cumulative_Reward': cumulative_rewards,
        'Mean_Reward': mean_rewards
    })

    # Concatenate original data with new calculated data
    combined_data = pd.concat([data, new_data], ignore_index=True)

    # Define the output file path and save
    output_file = os.path.join(output_dir, os.path.basename(file_path))
    combined_data.to_csv(output_file, index=False)
    
    print(f"Processed {file_path} and saved combined results to {output_file}")
