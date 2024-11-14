import os
import shutil

# Define the main directory and the destination directory
main_directory = '/research/d2/rshr/plappert/generated_images/imagenet/imagenet256-StyleGAN-XL'
destination_directory = '/research/d2/rshr/plappert/generated_images/imagenet/imagenet256-StyleGAN-XL-all'
# Create the destination directory if it doesn't exist
os.makedirs(destination_directory, exist_ok=True)

# Loop through each subdirectory and file
for subdir in os.listdir(main_directory):
    subdir_path = os.path.join(main_directory, subdir)
    if os.path.isdir(subdir_path):  # Ensure it's a directory
        for file_name in os.listdir(subdir_path):
            file_path = os.path.join(subdir_path, file_name)
            if os.path.isfile(file_path):  # Ensure it's a file
                # Create a new filename with the subdirectory name prefixed
                new_file_name = f"{subdir}_{file_name}"
                destination_path = os.path.join(destination_directory, new_file_name)
                # Move the file
                shutil.move(file_path, destination_path)
# Step 2: Remove the original main directory
shutil.rmtree(main_directory)

# Step 3: Rename the destination directory to the original main directory
os.rename(destination_directory, main_directory)
print("finish")