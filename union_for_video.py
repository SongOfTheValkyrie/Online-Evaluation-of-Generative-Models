import os
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from prdc import compute_prdc
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
import cv2
import torch
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import Dataset
import glob
from torchvision import transforms
import numpy as np

# Get the number of available CUDA devices
num_devices = torch.cuda.device_count()
print(f"Number of available CUDA devices: {num_devices}")

for i in range(num_devices):
    print(f"Device {i}: {torch.cuda.get_device_name(i)}")

if torch.cuda.is_available():
  dev = "cuda:3"
  print(dev)
  device = torch.device(dev)
  # Get CUDA device information
  cuda_device = torch.cuda.get_device_name(device)
  print(f"Device Name: {cuda_device}")
  print(f"Compute Capability: {torch.cuda.get_device_capability(device)}")
else:
    print("CUDA is not available.")

if torch.cuda.is_available():
    device = torch.device("cuda:3")  # Change the index to select a different GPU
    print(f"Using device: {torch.cuda.get_device_name(device)}")
else:
    print("CUDA is not available.")

# Define video transformations (for example, resizing and normalizing each frame)
video_transform = transforms.Compose([
    transforms.Resize((299, 299)),  # Resize frames to InceptionV3 input size
    transforms.ToTensor(),  # Convert frames to tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # Normalize frames
])

# Paths to directories for real and generated videos
generated_video_dirs = [
    '/fastdata/vimb11/videodata/videos/ucf101/1class_gen_video',
    '/fastdata/vimb11/videodata/videos/ucf101/20classes_gen_video',
    '/fastdata/vimb11/videodata/videos/ucf101/40classes_gen_video',
    '/fastdata/vimb11/videodata/videos/ucf101/60classes_gen_video',
    '/fastdata/vimb11/videodata/videos/ucf101/80classes_gen_video',
    '/fastdata/vimb11/videodata/videos/ucf101/all_classes_video_gen'
]

# Directory to save the plots (for visualization)
save_dir = "/visinf/home/vimb11/masterthesis/Masterthesis/output/" 

# Utility function to get all subdirectory paths from a main directory
def get_directory_paths(main_directory):
    directory_paths = []
    for root, dirs, files in os.walk(main_directory):
        for dir_name in dirs:
            full_path = os.path.join(root, dir_name)
            directory_paths.append(full_path)
    return directory_paths

# Define the real dataset directory
imagenet_main_dir = '/fastdata/vimb11/UCF101/UCF-101'
all_imagenet_paths = get_directory_paths(imagenet_main_dir)
real_videos_paths = all_imagenet_paths[2:] 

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
        
        x = self.x.to(device)
        C, M = self.calculate_coefficient(embeds)
        # coefficient of power's law
        B, A = C[:, 0], torch.exp(C[:, 1])
        
        y_fit = A * torch.float_power(x.T, B)
        A_norm = A / y_fit.sum(dim=0)
        
        cm_3 = torch.sum(torch.float_power(x.T, B+3), dim=0)
        cm_2 = torch.sum(torch.float_power(x.T, B+2), dim=0)
        
        return cm_3 / (torch.sqrt(A_norm) * torch.sqrt(cm_2)), M
    
    def calculate_skewness_from_array(self, video_data_array, device='cpu', batch_size=48, num_workers=4):
        '''
        Calculate skewness and mean signal directly from a pre-loaded NumPy array.
        
        video_data_array: A NumPy array of shape (num_videos, num_frames, height, width, channels) 
                        containing the loaded video data.
        '''
        embedder = self.embedder
        embedder.eval()
        embedder = embedder.to(device)
        embedder.requires_grad_ = False
        
        print('Calculating Skewness from: ',len(video_data_array),' videos')
        
        dataset = ArrayDataset(video_data_array)  # Use a modified dataset class for NumPy arrays
        loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )
        
        skewness, mean_signal = [], []

        for i, batch in enumerate(loader):
            try:
                b, f, c, h, w = batch.shape[:]
                imgs = batch.view(-1, c, h, w).to(device)

                with torch.no_grad():
                    # Try embedding calculation
                    embeds = embedder(imgs).view(b, f, -1)
                    for embed in embeds:
                        sk, ms = self._calculate_skewness(embed)
                        skewness.append(sk.cpu())
                        mean_signal.append(ms.cpu())

            except TypeError as e:
                print(f"Skipping batch {i} due to TypeError: {e}")
                continue

            except Exception as e:
                print(f"Error with batch {i}: {e}")
                continue

        if skewness and mean_signal:
            skewness = torch.stack(skewness)
            mean_signal = torch.stack(mean_signal)

        return skewness, mean_signal

    def calculate_skewness(self, vid_dir, device='cpu', batch_size=48, num_workers=4) :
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
        
        print('Calculating Skewness from %s ...' % vid_dir)
        dataset = VidDataset(vid_dir)
        loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )
        
        skewness, mean_signal = [], []

        for i, batch in enumerate(loader):
                try:
                    b, f, c, h, w = batch.shape[:]
                    
                    imgs = batch.view(-1, c, h, w).to(device)

                    with torch.no_grad():
                        # Try embedding calculation
                        embeds = embedder(imgs).view(b, f, -1)
                        for embed in embeds:
                            sk, ms = self._calculate_skewness(embed)
                            skewness.append(sk.cpu())
                            mean_signal.append(ms.cpu())

                except TypeError as e:
                    print(f"Skipping batch {i} due to TypeError: {e}")
                    continue

                    
                except Exception as e:
                    print(f"Error with batch {i}: {e}")
                    continue
            
        if skewness and mean_signal:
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

    def stream_S(self, y_pred, y_true) :
        x = torch.Tensor(y_pred)
        y = torch.Tensor(y_true)
        
        # code from : https://github.com/LAIT-CVLab/TopPR
        score = compute_prdc(x, y, 5)
        
        return dict(stream_F = score.get('precision').item(), stream_D = score.get('recall').item())
    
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
            features_list.append(features.cpu().numpy())  # Move to CPU and convert to NumPy
    return np.concatenate(features_list, axis=0)
"""
print("Start Dataloading")
# Step 4: Define your transformation, dataset, and data loader
video_transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
# Load real video dataset
real_video_dataset = VideoFolderWithoutClass(roots=real_videos_paths, transform=video_transform, sample_size=10, max_frames=50)
real_video_loader = DataLoader(real_video_dataset, batch_size=8, shuffle=False)

# Load generated video datasets, one for each directory in `generated_video_dirs`
gen_video_datasets = [VideoFolderWithoutClass(roots=[gen_dir], transform=video_transform, sample_size=10, max_frames=50) for gen_dir in generated_video_dirs]
gen_video_loaders = [DataLoader(gen_dataset, batch_size=8, shuffle=False) for gen_dataset in gen_video_datasets]

# Print the number of real and generated videos
print(f"Number of real videos: {len(real_video_dataset)}")
for i, gen_loader in enumerate(gen_video_loaders):
    print(f"Number of videos in generated dataset {i+1}: {len(gen_video_datasets[i])}")
"""


class VidDataset(Dataset) :
    def __init__(self, vid_dir) :
        self.vids = sorted(glob.glob(os.path.join(vid_dir, '*.npy')))
        self.preprocess = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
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
    
# Directory to save real videos as .npy files
real_save_dir = "/fastdata/vimb11/UCF101/npyfiles"  # Change to your desired directory
gen_save_dir_prefix = [
                       "/fastdata/vimb11/videodata/numpy_files/1_class",
                       "/fastdata/vimb11/videodata/numpy_files/20_classes",
                       "/fastdata/vimb11/videodata/numpy_files/40_classes",
                       "/fastdata/vimb11/videodata/numpy_files/60_classes",
                       "/fastdata/vimb11/videodata/numpy_files/80_classes",
                       "/fastdata/vimb11/videodata/numpy_files/all_classes"]


# Define your custom embedder class
class CustomEmbedder(nn.Module):
    def __init__(self):
        super(CustomEmbedder, self).__init__()
        # Load ResNet50 and exclude the final classification layer
        self.resnet = torch.hub.load('facebookresearch/swav:main', 'resnet50', pretrained=True)
        # Remove the last fully connected layer of ResNet
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])  
        # Add a new linear layer to project down to 1000 features
        self.fc = nn.Linear(2048, 1000)  # Ensure this matches the output size you want

    def forward(self, x):
        x = self.resnet(x)  # Get embeddings from the backbone
        x = x.view(x.size(0), -1)  # Flatten the output from ResNet
        return self.fc(x)  # Transform to desired size


def calculate_ground_truth():

    ground_truth = {"STREAM-F": [],"STREAM-D":[],"STREAM-T":[] }
    NUM_EMBED = 1000
    # Create an instance of your custom embedder
    CUSTOM_EMBEDDER = CustomEmbedder()
    # Initialize the STREAM with the specified number of frames and embedding size
    stream = STREAM(num_frame=16, model=None, num_embed=NUM_EMBED)

    # Assign your custom embedder to the stream
    stream.embedder = CUSTOM_EMBEDDER
    real_skewness, real_mean_signal = stream.calculate_skewness(real_save_dir, device='cuda', batch_size=48)

    for fake_save_dir in gen_save_dir_prefix:
            fake_skewness, fake_mean_signal = stream.calculate_skewness(fake_save_dir, device='cuda', batch_size=48)
            
            # Compute STREAM-T between real and fake videos (Temporal correlation)
            #stream_T = stream.stream_T(real_skewness, fake_skewness)
            #print(f'STREAM-T : {stream_T}\n')
            
            # Compute STREAM-F (fidelity) and STREAM-D (diversity) between real and fake videos
            stream_S = stream.stream_S(real_mean_signal, fake_mean_signal)
            stream_F = stream_S['stream_F']
            stream_D = stream_S['stream_D']

            ground_truth["STREAM-F"].append(stream_F)
            ground_truth["STREAM-D"].append(stream_D)
            #ground_truth["STREAM-T"].append(stream_T)

            print(f'STREAM-F : {stream_F}\n')
            print(f'STREAM-D : {stream_D}\n\n')
    return ground_truth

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


# Replace ucb_stream_coverage with STREAM-D logic
def calculate_stream_D(counts,real_mean_signal, t_samples, real_features, gen_features, stream, arm, C=0.5, delta=0.0001):
    
     # Determine if gen_features is a path or pre-loaded array
    if isinstance(gen_features, str):  # If it's a path (directory)
        gen_mean_signal = stream.calculate_skewness(gen_features, device='cuda')[1]
    elif isinstance(gen_features, np.ndarray):  # If it's a NumPy array
        gen_mean_signal = stream.calculate_skewness_from_array(gen_features, device='cuda')[1]
    else:
        raise ValueError("gen_features must be either a file path (string) or a NumPy array.")
    
    # Calculate STREAM-D between real and generated features
    stream_S = stream.stream_S(real_mean_signal, gen_mean_signal)
    stream_D = stream_S['stream_D']  # Get diversity
    
    # Add exploration term
    stream_D_ucb_value = stream_D 
    
    return stream_D_ucb_value

import numpy as np

def ucb_calculation(i,gen_features_list,gen_mean_signal_cache,stream,real_mean_signal,t_samples,delta,stream_D_ucb_values,M,C):
            # Get the generated features for the ith arm
            gen_features = gen_features_list[i]
            gen_mean_signal = stream.calculate_skewness_from_array(gen_features, device='cuda')[1]
            gen_mean_signal_cache[i] = gen_mean_signal  # Cache the result
        
            if real_mean_signal.shape[0] != gen_mean_signal.shape[0]:
                gen_mean_signal = gen_mean_signal.mean(dim=0, keepdim=True).repeat(real_mean_signal.shape[0], 1)

            # Calculate V_i as the difference between real and generated signals
            V_i = np.abs(real_mean_signal - gen_mean_signal)
            threshold = V_i.cpu().numpy().mean()


            V_i_binary = (V_i > threshold).float()  # Binary indicator based on threshold
            # 1. Calculate the diversity term: (1 - V_i^M) for each sample
            diversity_term = 1 - np.power(V_i_binary, M)
            # Normalize the diversity term across arms
            diversity_term = (diversity_term - torch.min(diversity_term)) / (torch.max(diversity_term) - torch.min(diversity_term) + 1e-5)

            # 2. Calculate the exploration term
            exploration_term = (C * np.log((t_samples[i] + 1) / delta) / (t_samples[i] + 1))
            print("diversity term",torch.mean(diversity_term))
            print("exploration term ", exploration_term)

            # Compute the UCB-STREAM-D value
            stream_D_ucb_value = torch.mean(diversity_term) - exploration_term  # Penalize frequent arms
            stream_D_ucb_values[i] = stream_D_ucb_value  
          
            return stream_D_ucb_values

def combined_ucb_select_arm(ucb_stream_values,arm,counts, real_mean_signal, t_samples, gen_features_list, real_features, stream, alpha, n_arms, C=0.5, delta=0.0001, M=500, gen_mean_signal_cache=None):
    ucb_values = np.zeros(n_arms)

    if 0 in counts:
        print("not all arms explored now.")
        for i in range(n_arms):
            if counts[i] == 0:
                return i, ucb_stream_values, gen_mean_signal_cache  # Return early if the arm hasn't been pulled yet

            ucb_stream_values=ucb_calculation(i,gen_features_list,gen_mean_signal_cache,stream,real_mean_signal,t_samples,delta,ucb_stream_values,M,C)
    else:
            print("calculate skewness from arm ",arm)
            # Get the generated features for the ith arm
            ucb_stream_values=ucb_calculation(arm,gen_features_list,gen_mean_signal_cache,stream,real_mean_signal,t_samples,delta,ucb_stream_values,M,C)


    print("UCB values:", ucb_stream_values)

    # Return the arm based on the UCB values and the cached mean signals
    return np.argmax(ucb_stream_values), ucb_stream_values, gen_mean_signal_cache


import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd

def run_ucb(real_features, gen_features_list, n_rounds=100, alpha=0.25, M=250, number_of_samples=10, save_dir="plots"):
    n_arms = len(gen_features_list)
    counts = np.zeros(n_arms)
    total_stream_D = np.zeros(n_arms)
    total_samples_per_arm = np.zeros(n_arms)
    total_regret_ucb_stream_D = 0
    ucb_regret_history_stream_D = []
    ucb_selected_arms = []
    cumulative_rewards_stream_D = []
    mean_rewards_stream_D = []
    instantaneous_regrets_stream_D = []
    metric_differences_stream_D = []
    cumulative_metrics_stream_D = np.zeros(n_arms)
    
    # Array to store the Stream-D results for each arm
    stream_D_results = np.zeros(n_arms)

    # Ensure the save directory exists
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Initialize a list to store all generated features selected for each arm
    cumulative_gen_features = [[] for _ in range(n_arms)]
    total_samples_per_arm = np.zeros(n_arms)
    arm = -1
    
    # Cache for storing loaded `.npy` files for each arm
    loaded_gen_features = [None] * n_arms  # None initially, we will load features in chunks

    # Initialize your STREAM model
    NUM_EMBED = 1000
    CUSTOM_EMBEDDER = CustomEmbedder()
    stream = STREAM(num_frame=16, model=None, num_embed=NUM_EMBED)
    stream.embedder = CUSTOM_EMBEDDER
    #expected_stream_D = np.mean(ground_truth["STREAM-D"])
    real_mean_signal = stream.calculate_skewness(real_features, device='cuda')[1]

    # Initialize cache for storing generated mean signals
    gen_mean_signal_cache = [None] * n_arms
    ucb_stream_values = np.zeros(n_arms) 
    print(ucb_stream_values)
    
    for t in range(n_rounds):
        print(f"Round {t+1}")
        
        # Pass the cache to the combined UCB select arm function
        arm, ucb_stream_values, gen_mean_signal_cache = combined_ucb_select_arm(
            ucb_stream_values,
            arm,
            counts,                       # counts array
            real_mean_signal,
            total_samples_per_arm,         # total number of samples pulled from each arm
            cumulative_gen_features,       # the list of generated features for each arm
            real_features,                 # real feature data
            stream,                        # the STREAM model instance
            alpha,                         # exploration/exploitation balance
            n_arms,                        # number of arms
            gen_mean_signal_cache=gen_mean_signal_cache  # Pass the cache
        )
        print("picked arm ", arm)

        # Check if the features for the selected arm are already loaded
        if loaded_gen_features[arm] is None:
            # Load all `.npy` files for this arm once (we only load once per arm)
            npy_files = sorted([os.path.join(gen_features_list[arm], f) for f in os.listdir(gen_features_list[arm]) if f.endswith('.npy')])
            loaded_gen_features[arm] = [np.load(npy_file) for npy_file in npy_files]

        # Select the next `number_of_samples` from the loaded features for the selected arm
        start_idx = int(total_samples_per_arm[arm])
        end_idx = start_idx + number_of_samples
        
        if end_idx > len(loaded_gen_features[arm]):
            end_idx = len(loaded_gen_features[arm])

        gen_features_subset = loaded_gen_features[arm][start_idx:end_idx]

        # Accumulate the features for the selected arm
        cumulative_gen_features[arm].extend(gen_features_subset)
        cumulative_gen_features_array = np.array(cumulative_gen_features[arm])

        # Update the total number of samples pulled for this arm
        total_samples_per_arm[arm] += number_of_samples
        print("total_samples: ", total_samples_per_arm)
        
        # Calculate STREAM-D
        stream_D = calculate_stream_D(counts, real_mean_signal, total_samples_per_arm, real_features, cumulative_gen_features_array, stream, arm)
        

        # Save the current stream_D value for this arm and round
        stream_D_results[arm] = stream_D
        print("Stream-D", stream_D_results)
        counts[arm] += 1
        cumulative_metrics_stream_D[arm] = ((counts[arm] - 1) * cumulative_metrics_stream_D[arm] + stream_D) / counts[arm]
        cumulative_reward_stream_D = cumulative_metrics_stream_D[arm]

        #regret_stream_D = max(ground_truth["STREAM-D"]) - cumulative_reward_stream_D
        #total_regret_ucb_stream_D += regret_stream_D
        ucb_regret_history_stream_D.append(total_regret_ucb_stream_D)
        ucb_selected_arms.append(arm)

        mean_reward_stream_D = np.sum(total_stream_D) / (t + 1)
        cumulative_rewards_stream_D.append(cumulative_reward_stream_D)
        mean_rewards_stream_D.append(mean_reward_stream_D)
        #instantaneous_regrets_stream_D.append(regret_stream_D)
        #metric_difference_stream_D = abs(expected_stream_D - cumulative_reward_stream_D)
        #metric_differences_stream_D.append(metric_difference_stream_D)

    # Save the Stream-D results array
    stream_d_results_path = os.path.join(save_dir, "stream_d_results.csv")
    np.savetxt(stream_d_results_path, stream_D_results, delimiter=",")
    print(f"Stream-D results saved at {stream_d_results_path}")

    # Save the plots
    plt.figure(figsize=(12, 6))
    plt.plot(range(n_rounds), ucb_regret_history_stream_D, label="Cumulative Regret (STREAM-D)")
    plt.plot(range(n_rounds), cumulative_rewards_stream_D, label="Cumulative Reward (STREAM-D)")
    plt.xlabel("Rounds")
    plt.ylabel("Cumulative Regret/Reward")
    plt.title("UCB Performance on STREAM-D")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "stream_d_ucb_performance.png"))
    plt.close()

    # Save results as CSV
    results_df = pd.DataFrame({
        'Round': range(n_rounds),
        'Selected_Arm': ucb_selected_arms,
        'Cumulative_Regret_STREAM_D': ucb_regret_history_stream_D,
        'Cumulative_Reward_STREAM_D': cumulative_rewards_stream_D,
        'Mean_Reward_STREAM_D': mean_rewards_stream_D
    })
    savingpath = os.path.join(save_dir, "stream_d_ucb_results.csv")
    results_df.to_csv(savingpath, index=False)
    print("Results saved at ", savingpath)

    return results_df


# Ground truth for STREAM-D
#ground_truth = calculate_ground_truth()

("Let's UCB!")
run_ucb(
    real_features=real_save_dir,
    gen_features_list=gen_save_dir_prefix, 
    n_rounds=20,        
    alpha=0.25,          
    M=50,               
    number_of_samples=10,  
    save_dir="plots"     # Directory to save the images
)
