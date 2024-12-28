# Import required libraries
import numpy as np
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import cv2
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

# Custom Dataset class for videos
class VideoFolderWithoutClass(Dataset):
    def __init__(self, roots, transform=None, sample_size=None, max_frames=50):
        self.roots = roots if isinstance(roots, list) else [roots]
        self.transform = transform
        self.sample_size = sample_size
        self.max_frames = max_frames

        # Collect video paths
        self.videos = []
        for root in self.roots:
            self.videos.extend([os.path.join(root, f) for f in os.listdir(root) if os.path.isfile(os.path.join(root, f)) and f.endswith('.gif')])

        # Filter valid videos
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
        return ret

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        video_path = self.videos[idx]
        frames = self._load_video(video_path)

        # Align temporal dimension to 50 frames
        frames = align_temporal_dimension(frames, target_frames=self.max_frames)

        # Resize spatial dimensions to (299x299)
        frames = [cv2.resize(frame.numpy().transpose(1, 2, 0), (299, 299)) for frame in frames]
        frames = [torch.tensor(frame).permute(2, 0, 1) for frame in frames]

        # Apply transformations if provided
        if self.transform:
            frames = [self.transform(frame) for frame in frames]

        # Stack frames into a tensor
        frames = torch.stack(frames, dim=0)
        return frames, idx

    def _load_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(torch.tensor(frame).permute(2, 0, 1))  # Convert to (C, H, W)
        cap.release()
        return frames


# Function to align the number of frames to a fixed target (50)
def align_temporal_dimension(video, target_frames=50):
    current_frames = len(video)
    if current_frames < target_frames:
        # Duplicate frames to match target count
        factor = target_frames // current_frames
        remainder = target_frames % current_frames
        aligned_video = video * factor + video[:remainder]
    elif current_frames > target_frames:
        # Truncate frames to target count
        indices = torch.linspace(0, current_frames - 1, target_frames).long()
        aligned_video = [video[i] for i in indices]
    else:
        aligned_video = video
    return aligned_video


# Function to save processed videos as .npy files
def save_videos_as_npy(dataloader, save_dir, prefix="video", target_frames=50, target_height=299, target_width=299):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for i, (videos, _) in enumerate(dataloader):
        for j, video in enumerate(videos):
            # Convert video tensor to NumPy
            video_numpy = video.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)  # Shape: (frames, height, width, channels)
            npy_path = os.path.join(save_dir, f"{prefix}_{i * len(videos) + j:05d}.npy")
            np.save(npy_path, video_numpy)
            print(f"Saved: {npy_path} - Shape: {video_numpy.shape}")


# Main script
if __name__ == "__main__":
    # Define input and output directories
    video_dir = "/research/d2/rshr/plappert/timelapse/clusters/cluster_3"
    gen_save_dir = "/research/d2/rshr/plappert/timelapse/clusters/cluster_5"

    # Define transformation pipeline
    video_transform = transforms.Compose([
        transforms.Lambda(lambda x: x.float() / 255.0),  # Convert to float and normalize to [0, 1]
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Initialize dataset and DataLoader
    gen_video_dataset = VideoFolderWithoutClass(roots=video_dir, transform=video_transform, sample_size=10000, max_frames=50)
    gen_video_loader = DataLoader(gen_video_dataset, batch_size=8, shuffle=False)

    # Process and save videos
    save_videos_as_npy(gen_video_loader, gen_save_dir, target_frames=50, target_height=299, target_width=299)
