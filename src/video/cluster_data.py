import os
import shutil
import numpy as np
import torch
from torchvision.models.video import r3d_18
from torchvision.transforms import Compose, ToTensor, Normalize
from torch.utils.data import DataLoader, Dataset
from sklearn.cluster import KMeans
from tqdm import tqdm
import cv2
from PIL import Image

# Custom Dataset for loading video numpy files
class VidDataset(Dataset):
    def __init__(self, vid_dir, transform=None):
        self.vid_files = sorted([os.path.join(vid_dir, f) for f in os.listdir(vid_dir) if f.endswith('.npy')])
        self.transform = transform

    def __len__(self):
        return len(self.vid_files)

    def __getitem__(self, idx):
        # Load video data
        vid_path = self.vid_files[idx]
        vid_data = np.load(vid_path)  # Shape: (50, 299, 299, 3)
        processed_frames = []

        for frame in vid_data:
            # Ensure data type is uint8
            image_uint8 = frame.astype(np.uint8)

            # Debugging: Print shape and type of frame
            #print(f"Frame before preprocessing: {image_uint8.shape}, dtype: {image_uint8.dtype}")

            # Convert RGB to BGR for OpenCV and resize
            image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)
            resized_image = cv2.resize(image_bgr, (112, 112))

            # Convert back to RGB for PIL and apply preprocessing
            image_rgb = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)

            if self.transform:
                processed_image = self.transform(pil_image)
                processed_frames.append(processed_image)

        # Stack all processed frames into a single tensor
        vid_tensor = torch.stack(processed_frames)  # Shape: (50, 3, 112, 112)
        
        # Debugging: Print shape of processed tensor
        #print(f"Processed video tensor shape: {vid_tensor.shape}")

        return vid_tensor, vid_path

# Transformation pipeline for video frames
transform = Compose([
    ToTensor(),  # Convert PIL Image to PyTorch tensor
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize channels
])

# Initialize Dataset and DataLoader
vid_dir = "/research/d2/rshr/plappert/MeBT/results/sky/numpy"
dataset = VidDataset(vid_dir, transform=transform)
data_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

# Load ResNet-3D model and pre-trained weights
model = r3d_18(pretrained=False)
weights_path = "/research/d2/rshr/plappert/Masterthesis/src/video/r3d_18.pth"  # Update with your actual path
model.load_state_dict(torch.load(weights_path))
model.eval()
def extract_features(data_loader, model):
    features, paths = [], []
    with torch.no_grad():
        for videos, paths_batch in tqdm(data_loader, desc="Extracting Features"):
            # Debug: Print input shape before rearranging
            #print(f"Input shape to model (before rearranging): {videos.shape}")  # Should be (batch_size, 50, 3, 112, 112)

            # Rearrange tensor dimensions
            videos = videos.permute(0, 2, 1, 3, 4)  # Convert to (batch_size, 3, 50, 112, 112)

            # Debug: Print shape after rearranging
            #print(f"Input shape to model (after rearranging): {videos.shape}")  # Should be (batch_size, 3, 50, 112, 112)

            # Pass to model
            outputs = model(videos)  # Extract features
            features.append(outputs.cpu().numpy())
            paths.extend(paths_batch)
    return np.vstack(features), paths



# Extract features
features, paths = extract_features(data_loader, model)

# Clustering function
def perform_clustering(features, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(features)
    return labels

# Perform clustering
n_clusters = 5  # Adjust number of clusters as needed
cluster_labels = perform_clustering(features, n_clusters=n_clusters)

# Organize files into cluster directories
def organize_files_by_cluster(cluster_labels, file_paths, base_path):
    for label, file_path in zip(cluster_labels, file_paths):
        cluster_dir = os.path.join(base_path, f'cluster_{label}')
        os.makedirs(cluster_dir, exist_ok=True)
        shutil.copy(file_path, cluster_dir)
    print(f"Files organized into {n_clusters} clusters at {base_path}")

# Organize clustered files
output_dir = "/research/d2/rshr/plappert/MeBT/results/sky/clusters"
organize_files_by_cluster(cluster_labels, paths, output_dir)
