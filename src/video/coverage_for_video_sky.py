import os
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from prdc import compute_prdc
import pdb
import random
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet50  
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
import cv2
import math
import torch
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import Dataset
import glob
from torchvision import transforms
import numpy as np
import sklearn
torch.cuda.empty_cache()
# Get the number of available CUDA devices
num_devices = torch.cuda.device_count()
print(f"Number of available CUDA devices: {num_devices}")
device = torch.device("cuda")  
print(device)

# Define video transformations (for example, resizing and normalizing each frame)
video_transform = transforms.Compose([
    transforms.Resize((299, 299)),  # Resize frames to InceptionV3 input size
    transforms.ToTensor(),  # Convert frames to tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # Normalize frames
])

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


def get_kth_value(unsorted, k, axis=-1):
    """
    Args:
        unsorted: numpy.ndarray of any dimensionality.
        k: int
    Returns:
        kth values along the designated axis.
    """
    indices = np.argpartition(unsorted, k, axis=axis)[..., :k]
    k_smallests = np.take_along_axis(unsorted, indices, axis=axis)
    kth_values = k_smallests.max(axis=axis)
    return kth_values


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


def compute_prdc(real_features, fake_features, nearest_k):
    """
    Computes precision, recall, density, and coverage given two manifolds.

    Args:
        real_features: numpy.ndarray([N, feature_dim], dtype=np.float32)
        fake_features: numpy.ndarray([N, feature_dim], dtype=np.float32)
        nearest_k: int.
    Returns:
        dict of precision, recall, density, and coverage.
    """

    real_nearest_neighbour_distances = compute_nearest_neighbour_distances(
        real_features, nearest_k)
    fake_nearest_neighbour_distances = compute_nearest_neighbour_distances(
        fake_features, nearest_k)
    distance_real_fake = compute_pairwise_distance(
        real_features, fake_features)

    precision = (
            distance_real_fake <
            np.expand_dims(real_nearest_neighbour_distances, axis=1)
    ).any(axis=0).mean()

    recall = (
            distance_real_fake <
            np.expand_dims(fake_nearest_neighbour_distances, axis=0)
    ).any(axis=1).mean()

    density = (1. / float(nearest_k)) * (
            distance_real_fake <
            np.expand_dims(real_nearest_neighbour_distances, axis=1)
    ).sum(axis=0).mean()

    coverage = (
            distance_real_fake.min(axis=1) <
            real_nearest_neighbour_distances
    ).mean()

    return dict(precision=precision, recall=recall,
                density=density, coverage=coverage)

class ArrayDataset(Dataset):
    def __init__(self, video_data_array):
        # The array should be in shape (num_videos, num_frames, height, width, channels)
        self.video_data_array = video_data_array
        self.preprocess = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
    def __len__(self):
        return len(self.video_data_array)
    
    def __getitem__(self, idx):
        vid_data = self.video_data_array[idx]  # Get the video data at index `idx`
        processed_frames = []

        for i, image in enumerate(vid_data):
            image_uint8 = image.astype(np.uint8)
            
            if image_uint8.shape[0] == 3 and image_uint8.shape[1] == 299 and image_uint8.shape[2] == 299:
                # Reorder dimensions from (3, 299, 299) to (299, 299, 3)
                image_uint8 = np.transpose(image_uint8, (1, 2, 0))
                
            # Convert the frame using cv2 instead of PIL
            image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)  # Convert RGB to BGR for OpenCV
            resized_image = cv2.resize(image_bgr, (224, 224))  # Resize to match expected input size
            
            # Convert the resized frame from NumPy array to PIL Image
            pil_image = Image.fromarray(resized_image)
            processed_image = self.preprocess(pil_image)
            processed_frames.append(processed_image)

        # Stack all processed frames into a single tensor
        vid_tensor = torch.stack(processed_frames)
        return vid_tensor


class STREAM :
    def __init__(self, num_frame, model=None, num_embed=None) :
        # number of frame per video
        self.num_frame = num_frame
        
        if model == 'swav' :
            # code from : https://github.com/facebookresearch/swav
            self.embedder = torch.hub.load('facebookresearch/swav:main', 'resnet50')
            self.num_embed = 2048
        elif model == 'dinov2' :
            # code from : https://github.com/facebookresearch/dinov2
            self.embedder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            self.num_embed = 384
        else :
            self.num_embed = num_embed
        
        # calculate coefficient for power's law fitting
        x = torch.arange(1, num_frame//2+1, 1.0).view(1, num_frame//2)
        self.x = x.repeat(self.num_embed, 1, 1).view(-1, num_frame//2)

        x = torch.concat([torch.log(x), torch.ones_like(x)], dim=0)        
        D = torch.mm(x.T, torch.mm(x, x.T).inverse())
        self.D = D.repeat(self.num_embed, 1, 1)
    
    def calculate_coefficient(self, embeds) : # (f, n)
        device = embeds.device
        
        signal = torch.fft.fftn(input=embeds, dim=0)[:1+self.num_frame//2]
        amp = 2 * abs(signal) / (signal.shape[0])
        M = amp[0]
        amp = amp[1:]
        amp = amp + 1e-6 * torch.ones_like(amp).to(device)
        
        y = torch.log(amp).transpose(0, 1).view(-1, 1, amp.shape[0]) # (n, 1, f/2)
        
        # power's law fitting
        C = torch.bmm(y, self.D.to(device)).view(-1, 2) # (n, 2)
        
        return C, M 
        
    def _calculate_skewness(self, embeds) : 
        # calculate skewness of single feature
        device = embeds.device
        
        #x = self.x.to(device)
        C, M = self.calculate_coefficient(embeds)
        # coefficient of power's law
        #B, A = C[:, 0], torch.exp(C[:, 1])
        
        #y_fit = A * torch.float_power(x.T, B)
        #A_norm = A / y_fit.sum(dim=0)
        
        #cm_3 = torch.sum(torch.float_power(x.T, B+3), dim=0)
        #cm_2 = torch.sum(torch.float_power(x.T, B+2), dim=0)
        #skewness=cm_3 / (torch.sqrt(A_norm) * torch.sqrt(cm_2))
        return  M
    
    def calculate_skewness_from_array(self, video_data_array, device='cuda', batch_size=5, num_workers=4):
        '''
        Calculate skewness and mean signal directly from a pre-loaded NumPy array.

        video_data_array: A NumPy array of shape (num_videos, num_frames, height, width, channels) 
                        containing the loaded video data.
        blur_percentage: The percentage of blurriness to be applied to the video frames.
        '''
        embedder = self.embedder
        embedder.eval()
        embedder = embedder.to(device)
        embedder.requires_grad_ = False
        
        print(f'Calculating Skewness from {len(video_data_array)} samples%')
        #pdb.set_trace()
        dataset = ArrayDataset(video_data_array)  # Use a modified dataset class for NumPy arrays
        loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )
        
        skewness, mean_signal = [], []
        print("start skewness calculation..")
        for i, batch in enumerate(loader):
            try:
                b, f, c, h, w = batch.shape[:]
                imgs = batch.view(-1, c, h, w).to(device)
                with torch.no_grad():
                    # Calculate embeddings
                    embeds = embedder(imgs).view(b, f, -1)
                    for embed in embeds:
                        ms = self._calculate_skewness(embed)
                        mean_signal.append(ms.cpu())
                    torch.cuda.empty_cache()
                del imgs, embeds
                torch.cuda.empty_cache()

            except TypeError as e:
                print(f"Skipping batch {i} due to TypeError: {e}")
                continue

            except Exception as e:
                print(f"Error with batch {i}: {e}")
                continue

        mean_signal = torch.stack(mean_signal).cpu().numpy()
        print("finished skewness calculation")
        return mean_signal
    
    def load_numpy_files(self,vid_dir,batch_size=48, num_workers=4):
        embedder = self.embedder
        embedder.eval()
        embedder = embedder.to(device)
        embedder.requires_grad_ = False
        
        print(f'Calculating Skewness from {len(vid_dir)} samples')
        dataset = VidDataset(vid_dir)
        loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers
        )
        return loader

    def calculate_skewness(self, vid_dir, device='cuda', batch_size=128, num_workers=8) :
        '''
        <vid_dir>
        ├── vid_00000.npy
        ├── vid_00001.npy
        ├── ...
        ├── vid_02046.npy
        └── vid_02047.npy
        
        vid_%05d.npy
        * dtype : np.uint8 (0 ~ 255)
        * shape : (f, h, w, c) 
        '''
        
        embedder = self.embedder
        embedder.eval()
        embedder = embedder.to(device)
        embedder.requires_grad_ = False
        
        print(f'Calculating Skewness')
        
        dataset = VidDataset(vid_dir)
        loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )
        
        skewness, mean_signal = list(), list()
        print("start skewness calculation...")
        for batch in tqdm(loader) :
            b, f, c, h, w = batch.shape[:]
            imgs = batch.view(-1, c, h, w).to(device)
            with torch.no_grad() :
                embeds = embedder(imgs).view(b, f, -1)
                for embed in embeds :
                    sk, ms = self._calculate_skewness(embed)
                    
                    skewness.append(sk.cpu().numpy())
                    mean_signal.append(ms.cpu().numpy())
                    torch.cuda.empty_cache()
            del imgs, embeds
            torch.cuda.empty_cache()

    
        skewness = torch.stack(skewness)
        mean_signal = torch.stack(mean_signal)
        return skewness, mean_signal

        
    def corr(self, y_pred, y_true):
        # calculate correlation between prediction and ground truth
        x = torch.Tensor(y_pred)
        y = torch.Tensor(y_true)
        
        vx = x - torch.mean(x)
        vy = y - torch.mean(y)
        
        cov = torch.sum(vx * vy)
        
        corr = cov / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)) + 1e-12)
        return corr ** 2

    def stream_T(self, y_pred, y_true):
        x = torch.Tensor(y_pred)
        y = torch.Tensor(y_true)

        dim = x.shape[1]
        size = x.shape[0]
        cor_sq = []

        for iloop in range(dim):
            REAL = y[:, iloop]
            FAKE = x[:, iloop]
            MIN = int(torch.min(torch.min(REAL), torch.min(FAKE)).numpy()) - 1
            MAX = int(torch.max(torch.max(REAL), torch.max(FAKE)).numpy()) + 1
            
            REAL = torch.histogram(REAL, bins = 50, range = (MIN, MAX), density = False)[0]/size
            FAKE = torch.histogram(FAKE, bins = 50, range = (MIN, MAX), density = False)[0]/size

            cor_sq.append(self.corr(FAKE, REAL).numpy())
        return np.mean(cor_sq)

    def stream_S(self, y_pred, y_true,nearest_k=3) :
        x = torch.Tensor(y_pred)
        y = torch.Tensor(y_true)
        # code from : https://github.com/LAIT-CVLab/TopPR

        score = compute_prdc(x, y, nearest_k)
        return dict(stream_F = score.get('precision').item(), stream_D = score.get('recall').item(), stream_C=score.get('coverage').item())

    def apply_blur(self, video, blur_percentage):
        if blur_percentage > 0:
            ksize = int(blur_percentage * 50)  # Kernel size based on blur percentage
            ksize = ksize + 1 if ksize % 2 == 0 else ksize  # Kernel size must be odd
            for i in range(video.shape[0]):
                video[i] = cv2.GaussianBlur(video[i], (ksize, ksize), 0)
        return video
    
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

    # Ensure that the frame transformations are being applied correctly
    def __getitem__(self, idx):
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

    # Add visualize_samples method
    def visualize_samples(self, num_samples=1, num_frames=10):
        fig, axes = plt.subplots(num_samples, num_frames, figsize=(20, 5 * num_samples))

        for i in range(num_samples):
            video_idx = np.random.randint(0, len(self.videos))
            frames = self._load_video(self.videos[video_idx])

            for j in range(min(len(frames), num_frames)):
                axes[i, j].imshow(frames[j].permute(1, 2, 0).numpy())  # Convert back to HWC for visualization
                axes[i, j].axis('off')

        plt.show()

# Feature extraction function for I3D
def extract_video_features_i3d(loader, model, device):
    features_list = []
    with torch.no_grad():
        for videos, _ in tqdm(loader, desc="Extracting video features with I3D"):
            videos = videos.to(device)
        
            # Transpose to (batch_size, 3, num_frames, height, width)
            videos = videos.permute(0, 2, 1, 3, 4)  # Fix the dimension orderi
            # Get features from I3D model
            features = model(videos)  # Get features from I3D model
            features_list.append(features.numpy())  # Move to CPU and convert to NumPy
    return np.concatenate(features_list, axis=0)

class VidDataset(Dataset) :
    def __init__(self, vid_dir) :
         self.vid_files = sorted(vid_dir)

    def __len__(self) :
        return len(self.vids)
    
    def __getitem__(self, idx):
        # Get the path to the video file
        vid_pth = self.vids[idx]
        vid_data = np.load(vid_pth)
        processed_frames = []

        # Iterate over each frame in the video
        for i, image in enumerate(vid_data):
            image_uint8 = image.astype(np.uint8)
            # Check the number of channels in the image
            
            if image_uint8.shape[0] == 3 and image_uint8.shape[1] == 299 and image_uint8.shape[2] == 299:
                image_uint8 = np.transpose(image_uint8, (1, 2, 0))
            # Convert the frame using cv2 instead of PIL
            image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)  # Convert RGB to BGR for OpenCV
            resized_image = cv2.resize(image_bgr, (224, 224))  # Resize to match expected input size
    	    # Resize to match expected input size
            # Convert the resized frame from NumPy array to PIL Image
            pil_image = Image.fromarray(resized_image) 
            processed_image = self.preprocess(pil_image)
            processed_frames.append(processed_image)

        # Stack all processed frames into a single tensor
        vid_tensor = torch.stack(processed_frames)
        return vid_tensor
    


# Define your custom embedder class
class CustomEmbedder(nn.Module):
    def __init__(self):
        super(CustomEmbedder, self).__init__()
        # Load ResNet50 model structure without pretrained weights

        self.resnet = resnet50(pretrained=False)  # Load the architecture without pre-trained weights
        
        # Load pre-trained weights from the local file
        state_dict = torch.load('/research/d2/rshr/plappert/Masterthesis/src/video/resnet50.pth', map_location='cuda' if torch.cuda.is_available() else 'cpu')
        filtered_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items() if "projection_head" not in k and "prototypes" not in k}
        self.resnet.load_state_dict(filtered_state_dict,strict=False)

        # Remove the last fully connected layer (classification layer)
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])
        
        # Add a new linear layer to project down to 1000 features
        self.fc = nn.Linear(2048, 1000)  # Ensure the output matches your requirements

    def forward(self, x):
        x = self.resnet(x)  # Get embeddings from the backbone
        x = x.view(x.size(0), -1)  # Flatten the output from ResNet
        return self.fc(x)  # Transform to desired size


def calculate_ground_truth(real_save_dir,gen_save_dir_density,batch_size=48,num_workers=4):
    ground_truth = {"STREAM-F": [], "STREAM-D": [], "STREAM-T": [],"STREAM-C": []}
    NUM_EMBED = 1000
    CUSTOM_EMBEDDER = CustomEmbedder()
    stream = STREAM(num_frame=16, model=None, num_embed=NUM_EMBED)
    stream.embedder = CUSTOM_EMBEDDER
    #pdb.set_trace()
    real_mean_signal = stream.calculate_skewness_from_array(real_save_dir,device='cuda')

    for fake_save_dir in gen_save_dir_density:
        # Compute STREAM-T between real and fake videos (Temporal correlation)
        #stream_T = stream.stream_T(real_skewness, fake_skewness)
        #print(f'STREAM-T : {stream_T}\n')
        gen_mean_signal = stream.calculate_skewness_from_array(fake_save_dir, device='cuda')
        # Compute STREAM-F (fidelity) and STREAM-D (diversity) between real and fake videos
        #pdb.set_trace()
        print("start calculating stream...")
        stream_S = stream.stream_S(real_mean_signal, gen_mean_signal)
        stream_C = stream_S['stream_C']

        ground_truth["STREAM-C"].append(stream_C)

        print(f'-> STREAM-C: {stream_C}\n')
    print(real_mean_signal)
    return ground_truth, real_mean_signal, stream

#change this to STREAM-D
def compute_expected_stream_D(real_features, gen_features_list, stream):
    all_gen_features = np.concatenate(gen_features_list, axis=0)
    
    # Compute STREAM-D for each generated dataset
    real_mean_signal = stream.calculate_skewness(real_features, device='cuda')[1]  # Only need mean_signal
    expected_D_list = []
    
    for gen_features in gen_features_list:
        gen_mean_signal = stream.calculate_skewness(gen_features, device='cuda')[1]
        stream_S = stream.stream_S(real_mean_signal, gen_mean_signal)
        expected_D_list.append(stream_S['stream_D'])  # Store STREAM-D for each generated dataset
    
    expected_D = np.mean(expected_D_list)  # Average STREAM-D across all generated datasets
    return expected_D

def calculate_stream(real_mean_signal, gen_features,stream):
    # Determine if gen_features is a path or pre-loaded array
    #pdb.set_trace()
    if isinstance(gen_features, list):  # If it's a path (directory)
        gen_mean_signal = stream.calculate_skewness(gen_features, device='cuda')
    elif isinstance(gen_features, np.ndarray):  # If it's a NumPy array
        gen_mean_signal = stream.calculate_skewness_from_array(gen_features[1], device='cuda')
    else:
        raise ValueError("gen_features must be either a file path (string) or a NumPy array.")
    
    # Calculate STREAM-F between real and generated features
    stream_S = stream.stream_S(real_mean_signal, gen_mean_signal)
    return stream_S


def compute_coverage(real_features, fake_features, k=5):
    radii = compute_nearest_neighbour_distances(real_features, k)
    distances = compute_pairwise_distance(fake_features, real_features)
    
    coverages = []
    for i, r_xi in enumerate(radii):
        found = np.any(distances[:, i] < r_xi)
        coverages.append(found)
    
    coverage = np.mean(coverages)
    return coverage, radii

def stream_f_ucb_calculation(arm_rewards, total_rounds, times_selected, delta=0.05):
    """
    Calculate the UCB value using Hoeffding's inequality for the STREAM-F metric.

    Parameters:
    - arm_rewards: The rewards obtained for the arm.
    - total_rounds: The total number of rounds that have been played.
    - times_selected: The number of times this arm has been selected.
    - delta: The confidence level
    Returns:
    - UCB value for the arm.
    """
    if times_selected == 0:
        return float('inf')  # Encourage exploration if the arm hasn't been selected yet.

    # Calculate the average reward for this arm
    average_reward = np.mean(arm_rewards)

    # Apply Hoeffding's bound to compute the confidence interval
    confidence = math.sqrt((math.log(total_rounds / delta)) / (2 * times_selected))

    # UCB value: average reward + confidence bound
    ucb_value = average_reward + confidence

    return min(ucb_value, 1.0)  # Ensure UCB value is bounded between 0 and 1


def greedy_policy(df, arms):
    # If each arm hasn't been selected at least once, select the unselected arms first
    selected_arms = df['Selected_Arm'].unique()
    for arm in arms:
        if arm not in selected_arms:
            return arm  
    scores = df.groupby('Selected_Arm')['Reward'].mean()
    return scores.idxmax()

def ucb_select_arm(counts, t_samples, coverage_data, real_features, r_X_i, C=0.00009, delta=0.1, M=10):
    n_arms = len(counts)
    ucb_values = np.zeros(n_arms)
    number_of_samples = real_features.shape[0] 
    for i in range(n_arms):
        if counts[i] == 0:
            return i  # If an arm has not been selected yet, select it

        #we take generated data from ith arm
        gen_feature = coverage_data[i]
        dist_XY = compute_pairwise_distance(gen_feature, real_features)

        exploration_term = (C * np.log((t_samples[i]+1) / delta) / (t_samples[i]+1))
        print("exploration term ",exploration_term)
        V = np.zeros(number_of_samples)

        for j in range(number_of_samples):
            V[j] = np.mean(dist_XY[:,j] > r_X_i[j])
    
        # Calculate the UCB coverage
        ucb_values[i] = np.mean(1 - (V-exploration_term)**M )
    # Print UCB values with full precision
    print("samples ",t_samples)
    print([f"{ucb_value:.16f}" for ucb_value in ucb_values])
    return np.argmax(ucb_values)

# Define a function to calculate moving average
def moving_average(data, window_size):
    return pd.Series(data).rolling(window=window_size).mean().tolist()
   
def run_ucb(real_features, gen_features_list, metric_type="stream-F",mab_type="UCB", n_rounds=10, M=1, number_of_samples=20,C=0.00009, delta=0.1,seed=17):
    n_arms = len(gen_features_list)
    print(n_arms)
    np.random.seed(seed)
    rewards=[]
    NUM_EMBED = 1000
    CUSTOM_EMBEDDER = CustomEmbedder()
    stream = STREAM(num_frame=16, model=None, num_embed=NUM_EMBED)
    stream.embedder = CUSTOM_EMBEDDER
    loaded_gen_features = [None] * n_arms 
    total_samples_per_arm = np.zeros(n_arms)
    arms=n_arms-1
    for arms in range(n_arms):
        print(f"Processing arm {arms}")
        npy_files = sorted([os.path.join(gen_features_list[arms], f) for f in os.listdir(gen_features_list[arms]) if f.endswith('.npy')])
        
        if not npy_files:
            print(f"No `.npy` files found for arm {arms}.")
            continue

        random.shuffle(npy_files)  # Shuffle the file list

        valid_files = []
        for npy_file in npy_files[:2000]:
            try:
                # Attempt to load and validate file shape
                data = np.load(npy_file)
                if data.shape == (50, 299, 299, 3):  # Replace with your expected shape
                    valid_files.append(data)
                else:
                    print(f"Skipping {npy_file}: Unexpected shape {data.shape}")
            except Exception as e:
                print(f"Skipping {npy_file} due to error: {e}")

        loaded_gen_features[arms] = valid_files
        print(f"Loaded {len(loaded_gen_features[arms])} valid `.npy` files for arm {arms}.")

    # Process real features
    npy_files_real = sorted([os.path.join(real_features, f) for f in os.listdir(real_features) if f.endswith('.npy')])

    loaded_real_features = []
    for npy_file in npy_files_real:
        try:
            data = np.load(npy_file)
            if data.shape == (50, 299, 299, 3):  # Replace with your expected shape
                loaded_real_features.append(data)
            else:
                print(f"Skipping {npy_file}: Unexpected shape {data.shape}")
        except Exception as e:
            print(f"Skipping {npy_file} due to error: {e}")

    print(f"Loaded {len(loaded_real_features)} valid real `.npy` files.")



    print("number real features ",len(loaded_real_features))
    print("calculating ground truth")
    
    ground_truth,real_mean_signal,stream=calculate_ground_truth(loaded_real_features,loaded_gen_features)
    
    counts = np.zeros(n_arms)
    total_rewards = np.zeros(n_arms)
    total_regret_ucb = 0
    ucb_regret_history = []
    ucb_selected_arms = []
    cumulative_rewards = []
    mean_rewards = []
    instantaneous_regrets = []
    metric_differences = []
    # Specify the file path
    file_path = f'/research/d2/rshr/plappert/Masterthesis/video_output/coverage_test_ground_sky.txt'  # Replace with your desired file path

    # Write ground_truth data to a text file
    with open(file_path, 'w') as file:
        file.write("Ground Truth Values:\n")
        for key, values in ground_truth.items():
            file.write(f"{key.capitalize()}:\n")
            file.write(", ".join(map(str, values)) + "\n")
    # Initialize cumulative metrics for each arm
    cumulative_metrics = np.zeros(n_arms)
    history = pd.DataFrame(columns=['Round', 'Selected_Arm', 'Reward'])
    ground_truth_value = max(ground_truth["STREAM-C"])

    cumulative_gen_features = [[] for _ in range(n_arms)]
    gen_mean_signals=[[] for _ in range(n_arms)]
    images_picked_per_arm = {arm: 0 for arm in range(n_arms)}  # Dictionary to track number of images per arm
    real_nearest_neighbour_distances = compute_nearest_neighbour_distances(real_mean_signal, nearest_k=3)
    for t in range(n_rounds):
        if mab_type == "UCB":
            arm = ucb_select_arm(counts, total_samples_per_arm, gen_mean_signals, real_mean_signal, real_nearest_neighbour_distances, M=M,C=C, delta=delta)
        elif mab_type == "greedy":
            arm = greedy_policy(history[history['Round'] <= t], np.arange(n_arms))
        

        # Select the next `number_of_samples` from the loaded features for the selected arm
        start_idx = int(total_samples_per_arm[arm])
        end_idx = start_idx + number_of_samples
        
        if end_idx > len(loaded_gen_features[arm]):
            end_idx = len(loaded_gen_features[arm])

        gen_features_subset = loaded_gen_features[arm][start_idx:end_idx]

        # No need to apply the blur here since it is now done in `calculate_skewness_from_array`

        # Accumulate the features for the selected arm
        cumulative_gen_features[arm].extend(gen_features_subset)
        cumulative_gen_features_array = np.array(cumulative_gen_features[arm])

        # Update the total number of samples pulled for this arm
        total_samples_per_arm[arm] += number_of_samples
        print("total_samples: ", total_samples_per_arm)
        #pdb.set_trace()
        if total_samples_per_arm[arm] >= len(loaded_gen_features[arm]):
            print(total_samples_per_arm[arm])
            print(len(loaded_gen_features[arm]))
            print(f"Using ground truth for arm {arm} as cumulative features match total features.")
            reward = ground_truth["STREAM-C"][arm]
        else:
            # Calculate STREAM-F (previously Stream-D) by passing the blur percentage directly to `calculate_skewness_from_array`
            gen_mean_signal = stream.calculate_skewness_from_array(cumulative_gen_features_array, device='cuda')
            gen_mean_signals[arm] = gen_mean_signal
            # Compute STREAM-F (fidelity) and STREAM-D (diversity) between real and fake videos
            print("Start calculating stream...")
            stream_S = stream.stream_S(real_mean_signal, gen_mean_signal)
            print("stream_C", stream_S)
            reward = float(stream_S['stream_C'])


        # Update history with the selected arm and reward
        new_row = pd.DataFrame({'Round': [t + 1], 'Selected_Arm': [arm], 'Reward': [reward]})
        history = pd.concat([history, new_row], ignore_index=True)
        
        counts[arm] += 1
        total_rewards[arm] += reward
        
        # Calculate cumulative metrics and reward
        cumulative_metrics[arm] = ((counts[arm] - 1) * cumulative_metrics[arm] + reward) / counts[arm]
        cumulative_reward = cumulative_metrics[arm]
        #pdb.set_trace()
        # Calculate regret based on ground truth
        regret = ground_truth_value - reward
        total_regret_ucb += regret
        ucb_regret_history.append(total_regret_ucb)
        ucb_selected_arms.append(arm)
        rewards.append(reward)
        mean_reward = np.sum(total_rewards) / (t + 1)
        cumulative_rewards.append(cumulative_reward)
        mean_rewards.append(mean_reward)
        instantaneous_regrets.append(regret)
        
        # Calculate and store the difference from ground truth
        metric_difference = abs(ground_truth_value - cumulative_reward)
        metric_differences.append(metric_difference)

        # Debugging: Print intermediate results including number of images picked per arm
        print(f"Round: {t+1}, Selected Arm: {arm}, Reward ({metric_type}): {reward}, Ground Truth: {ground_truth_value}, Difference: {metric_difference}, Regret: {regret}, Total Regret: {total_regret_ucb}")
    # Apply moving average to instantaneous regrets
    window_size = 50
    smoothed_inst_regrets = moving_average(instantaneous_regrets, window_size)

    # Plot the cumulative regret
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), ucb_regret_history, label=f'UCB Regret ({metric_type})')
    plt.xlabel('Rounds')
    plt.ylabel('Cumulative Regret')
    plt.title(f'Cumulative Regret over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot the instantaneous regret
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), instantaneous_regrets, label=f'UCB Instantaneous Regret ({metric_type})')
    plt.plot(range(n_rounds), smoothed_inst_regrets, label=f'Smoothed UCB Instantaneous Regret ({metric_type})', color='orange')
    plt.xlabel('Rounds')
    plt.ylabel('Instantaneous Regret')
    plt.title(f'Instantaneous Regret over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot the metric differences
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), metric_differences, label=f'{metric_type.capitalize()} Difference')
    plt.xlabel('Rounds')
    plt.ylabel(f'{metric_type.capitalize()} Difference')
    plt.title(f'{metric_type.capitalize()} Difference over Time for UCB Policy ({metric_type})')
    plt.legend()
    plt.grid(True)
    plt.show()
    print(f"Total regret (UCB, {metric_type}):", total_regret_ucb)
    results_df = pd.DataFrame({
        'Round': range(n_rounds),
        'Selected_Arm': ucb_selected_arms,
        'Rewards':rewards,
        'Cumulative_Regret': ucb_regret_history,
        'Cumulative_Reward': cumulative_rewards,
        'Mean_Reward': mean_rewards,
        'Metric_Difference': metric_differences
    })
    
    return results_df



if torch.cuda.is_available():
  dev = "cuda"
  print(dev)
  device = torch.device(dev)
  # Get CUDA device information
  cuda_device = torch.cuda.get_device_name(device)
  print(f"Device Name: {cuda_device}")
  print(f"Compute Capability: {torch.cuda.get_device_capability(device)}")
else:
    print("CUDA is not available.")

# Ground truth for STREAM-D
real_features="/research/d2/rshr/plappert/timelapse/sky_timelapse/sky_train/numpy"
fake_save_dir="/research/d2/rshr/plappert/generated-videos/generated/videos/all_classes"
gen_features_list=[
                      "/research/d2/rshr/plappert/timelapse/generated_videos/numpy/all_classes",
                      "/research/d2/rshr/plappert/timelapse/clusters/cluster_0",
                      "/research/d2/rshr/plappert/timelapse/clusters/cluster_1",
                      "/research/d2/rshr/plappert/timelapse/clusters/cluster_2",
                      "/research/d2/rshr/plappert/timelapse/clusters/cluster_3",
                      "/research/d2/rshr/plappert/timelapse/clusters/cluster_4",
                      ]



metric_type="stream_C"

mab_type="UCB"
for i in range(5,6):
    results=run_ucb(real_features, gen_features_list, metric_type=metric_type,mab_type=mab_type, n_rounds=1500, M=600, number_of_samples=20,C=0.01, delta=0.01,seed=i)
    results_filename = f'/research/d2/rshr/plappert/Masterthesis/video_output/results_{metric_type}_sky_run_{i}_{mab_type}.csv'
    results.to_csv(results_filename, index=False)
    print(f"Results saved for iteration {i} to {results_filename}")

"""
mab_type="greedy"
for i in range(10,11):
    results=run_ucb(real_features, gen_features_list, metric_type=metric_type,mab_type=mab_type, n_rounds=400, M=600, number_of_samples=20,C=0.01, delta=0.01,seed=i)
    results_filename = f'/research/d2/rshr/plappert/Masterthesis/video_output/results_{metric_type}_sky_run_{i}_{mab_type}.csv'
    results.to_csv(results_filename, index=False)
    print(f"Results saved for iteration {i} to {results_filename}")
"""