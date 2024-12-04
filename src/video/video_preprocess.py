import numpy as np
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

#gen_save_dir_prefix = ["/fastdata/vimb11/videodata/numpy_files/20_classes"]

# Paths to directories for real and generated videos
generated_video_dirs = [
    '/research/d2/rshr/plappert/generated-videos/generated/videos/ucf101/topp0.92_topk2048_run0',
]
import random

class VideoFolderWithoutClass(Dataset):
    def __init__(self, roots, transform=None, sample_size=None, max_frames=None):
        self.roots = roots if isinstance(roots, list) else [roots]
        self.transform = transform
        self.sample_size = sample_size
        self.max_frames = max_frames

        # Get all video paths from multiple directories
        self.videos = []
        for root in self.roots:
            self.videos.extend([os.path.join(root, f) for f in os.listdir(root) if os.path.isfile(os.path.join(root, f)) and f.endswith('.avi')])

        # Filter out videos that have no frames
        self.videos = self._filter_videos_with_frames(self.videos)

        # Limit to sample_size if specified
        if sample_size is not None:
            self.videos = self.videos[:sample_size]

    def _filter_videos_with_frames(self, video_paths):
        valid_videos = []
        for video_path in video_paths:
            if self._has_frames(video_path):
                valid_videos.append(video_path)
            else:
                print(f"Skipping video {video_path} due to no frames")
        return valid_videos

    def _has_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        ret, _ = cap.read()
        cap.release()
        return ret  # If ret is True, the video has frames, otherwise it's empty

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        """
        video_path = self.videos[idx]
        frames = self._load_video(video_path)

        # Ensure the video has enough frames
        if len(frames) < self.max_frames:
            print(f"Skipping video {video_path}: insufficient frames ({len(frames)} frames).")
            return None, idx

        # Apply transformations
        if self.transform:
            frames = [self.transform(Image.fromarray(frame.numpy().astype('uint8').transpose(1, 2, 0))) for frame in frames]

        # Check that frames have 3 channels before stacking
        for i, frame in enumerate(frames):
            if frame.shape[0] != 3:
                print(f"Skipping frame {i} in video {video_path}: unexpected shape {frame.shape}.")
                return None, idx

        try:
            frames = torch.stack(frames, dim=0)  # Stack frames along time dimension
        except RuntimeError as e:
            print(f"Error stacking frames for video {video_path}: {e}")
            return None, idx

        return frames, idx
        """
        # Ensure that the frame transformations are being applied correctly
        video_path = self.videos[idx]
        frames = self._load_video(video_path)

        # Apply transformations while frames are still PIL images
        if self.transform:
            frames = [self.transform(Image.fromarray(frame.numpy().astype('uint8').transpose(1, 2, 0))) for frame in frames]

        # Check that frames have 3 channels before stacking
        for i, frame in enumerate(frames):
            if frame.shape[0] != 3:
                raise ValueError(f"Frame {i} does not have 3 channels, got {frame.shape[0]} channels instead.")

        frames = torch.stack(frames, dim=0)  # Stack frames along time dimension (num_frames, 3, height, width)

        return frames, idx

        

    def _load_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or (self.max_frames is not None and frame_count >= self.max_frames):
                break

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(torch.tensor(frame).permute(2, 0, 1))  # Convert to PyTorch format (CHW)

            frame_count += 1

        cap.release()
        return frames

# Feature extraction function for I3D
def extract_video_features_i3d(loader, model, device):
    features_list = []
    with torch.no_grad():
        for videos, _ in tqdm(loader, desc="Extracting video features with I3D"):
            videos = videos.to(device)
            print("Shape of videos before I3D:", videos.shape)  # Debugging shape

            # Transpose to (batch_size, 3, num_frames, height, width)
            videos = videos.permute(0, 2, 1, 3, 4)  # Fix the dimension ordering
            
            print("Shape of videos after transpose:", videos.shape)  # Debugging shape after transpose

            # Get features from I3D model
            features = model(videos)  # Get features from I3D model
            features_list.append(features.cpu().numpy())  # Move to CPU and convert to NumPy
    return np.concatenate(features_list, axis=0)



# Step 4: Define your transformation, dataset, and data loader
video_transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
# Load real video dataset
#real_video_dataset = VideoFolderWithoutClass(roots=real_videos_paths, transform=video_transform, sample_size=10, max_frames=50)
#real_video_loader = DataLoader(real_video_dataset, batch_size=8, shuffle=False)

# Load generated video datasets, one for each directory in `generated_video_dirs`
#gen_video_datasets = [VideoFolderWithoutClass(roots=[gen_dir], transform=video_transform, sample_size=100, max_frames=50) for gen_dir in generated_video_dirs]
#gen_video_loaders = [DataLoader(gen_dataset, batch_size=8, shuffle=False) for gen_dataset in gen_video_datasets]

# Print the number of real and generated videos
#print(f"Number of real videos: {len(real_video_dataset)}")
#for i, gen_loader in enumerate(gen_video_loaders):
#    print(f"Number of videos in generated dataset {i+1}: {len(gen_video_datasets[i])}")

def extract_video_features_i3d(loader, model, device, log_file_path):
    features_list = []
    with open(log_file_path, 'w') as log_file:  # Open the log file to save outputs
        with torch.no_grad():
            for videos, _ in tqdm(loader, desc="Extracting video features with I3D"):
                videos = videos.to(device)
                log_file.write(f"Shape of videos before I3D: {videos.shape}\n")  # Log input shape
                videos = videos.permute(0, 2, 1, 3, 4)  # Ensure correct shape for I3D
                log_file.write(f"Shape of videos after transpose: {videos.shape}\n")  # Log shape after transpose

                try:
                    # Get features from I3D model
                    features = model(videos)
                    log_file.write(f"Shape of features from I3D: {features.shape}\n")  # Log output shape
                    features_list.append(features.cpu().numpy())  # Move to CPU and convert to NumPy
                except RuntimeError as e:
                    log_file.write(f"RuntimeError occurred: {e}\n")
    return np.concatenate(features_list, axis=0)

def align_temporal_dimension(video, target_frames):
    current_frames = video.shape[0]  # Extract the current number of frames

    if current_frames < target_frames:
        # If the video has fewer frames than required, duplicate frames
        factor = target_frames // current_frames
        remainder = target_frames % current_frames
        aligned_video = torch.cat([video] * factor + [video[:remainder]], dim=0)
    elif current_frames > target_frames:
        # If the video has more frames than required, subsample frames
        indices = torch.linspace(0, current_frames - 1, target_frames).long()
        aligned_video = video[indices]
    else:
        # If the video already has the target number of frames, return it as is
        aligned_video = video

    return aligned_video

# Function to resize spatial dimensions (height and width)
def resize_spatial_dimensions(video, target_height, target_width):
    # Resize the spatial dimensions (height and width) using bilinear interpolation
    resized_video = F.interpolate(video, size=(target_height, target_width), mode='bilinear', align_corners=False)
    return resized_video

# Function to save videos from the dataloader as .npy files
def save_videos_as_npy(dataloader, save_dir, prefix="real", target_frames=16, target_height=299, target_width=299):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for i, (videos, _) in enumerate(dataloader):
        for j, video in enumerate(videos):
            print(f"Original video shape: {video.shape}")  # Debugging line
            print(f"Original path:{save_dir}")
            # Align temporal dimension
            video = align_temporal_dimension(video, target_frames)
            
            # Resize spatial dimensions
            video = resize_spatial_dimensions(video, target_height, target_width)
            
            # Permute to get the desired shape: (frames, height, width, channels)
            resized_video = video.permute(0, 2, 3, 1)  # Ensure shape is (f, h, w, c)
            
            # Convert to NumPy array with correct ordering (f, h, w, c)
            video_numpy = resized_video.cpu().numpy().astype(np.uint8)
            npy_path = os.path.join(save_dir, f"{prefix}_video_{i * len(videos) + j:05d}.npy")
            np.save(npy_path, video_numpy)
            print(f"Saved {npy_path} with shape {video_numpy.shape}")



def preprocess_videos(video_dir, corrected_dir):
    """
    This function loads all .npy video files from a directory, checks their dimensions,
    transposes the frames if necessary, and saves the corrected videos in a new directory.
    """
    # Create the corrected directory if it doesn't exist
    if not os.path.exists(corrected_dir):
        os.makedirs(corrected_dir)
    
    video_files = [f for f in os.listdir(video_dir) if f.endswith('.npy')]
    
    for video_file in video_files:
        video_path = os.path.join(video_dir, video_file)
        try:
            # Load the video data
            video_data = np.load(video_path)
            print(f"Processing {video_file}: original shape {video_data.shape}")

            # Check if the frames are in (3, 299, 299) format
            if video_data.shape[1:] == (3, 299, 299):
                # Transpose from (3, 299, 299) to (299, 299, 3)
                video_data = np.transpose(video_data, (0, 2, 3, 1))
                print(f"Transposed {video_file} to shape {video_data.shape}")
                
                # Save the transposed video to the corrected directory
                corrected_video_path = os.path.join(corrected_dir, video_file)
                np.save(corrected_video_path, video_data)
                print(f"Saved corrected {video_file} to {corrected_video_path}")
            else:
                print(f"{video_file} already has the correct shape {video_data.shape}")

        except Exception as e:
            print(f"Error processing {video_file}: {e}")
            continue

# Step 4: Define your transformation, dataset, and data loader
video_transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Utility function to get all subdirectory paths from a main directory
def get_directory_paths(main_directory):
    directory_paths = []
    for root, dirs, files in os.walk(main_directory):
        for dir_name in dirs:
            full_path = os.path.join(root, dir_name)
            directory_paths.append(full_path)
    return directory_paths
"""
# Define the real dataset directory
imagenet_main_dir = '/research/d2/rshr/plappert/UCF101/UCF-101/'
real_save_dir = "/research/d2/rshr/plappert/UCF101/numpy"
all_imagenet_paths = get_directory_paths(imagenet_main_dir)
real_videos_paths = all_imagenet_paths[2:] 

# Load real video dataset
real_video_dataset = VideoFolderWithoutClass(roots=real_videos_paths, transform=video_transform, sample_size=4000, max_frames=50)
real_video_loader = DataLoader(real_video_dataset, batch_size=8, shuffle=False)

# Save processed videos as .npy files
save_videos_as_npy(real_video_loader, real_save_dir,target_frames=16, target_height=299, target_width=299)
"""
# Input and output directories
video_dir = "/research/d2/rshr/plappert/generated-videos/generated/truncated/trunc_0.7/"
gen_save_dir = "/research/d2/rshr/plappert/generated-videos/generated/truncated/numpy/trunc_0.7"

# Load dataset and create a DataLoader
gen_video_dataset = VideoFolderWithoutClass(roots=video_dir, transform=video_transform, sample_size=2200, max_frames=50)
gen_video_loader = DataLoader(gen_video_dataset, batch_size=8, shuffle=False)

# Save processed videos as .npy files
save_videos_as_npy(gen_video_loader, gen_save_dir,  target_frames=16, target_height=299, target_width=299)
"""
# Example usage
video_dir = "/research/d2/rshr/plappert/generated-videos/generated/videos/all_classes"
corrected_dir = "/research/d2/rshr/plappert/generated-videos/generated/videos/all_classes"
print("preprocess videos...")
preprocess_videos(video_dir, corrected_dir)

# Example usage
video_dir = "/research/d2/rshr/plappert/UCF101/numpy"
corrected_dir = "/research/d2/rshr/plappert/UCF101/numpy"
print("preprocess videos...")
preprocess_videos(video_dir, corrected_dir)
"""
