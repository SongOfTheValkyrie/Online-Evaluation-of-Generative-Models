import os
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision import models
from PIL import Image, ImageFilter
import random
from torch.utils.data import Dataset
"""
#train data
def get_directory_paths(main_directory):
    directory_paths = []
    # Walk through the main directory and all its subdirectories
    for root, dirs, files in os.walk(main_directory):
        for dir_name in dirs:
            # Join the root with the directory name to get the full path
            full_path = os.path.join(root, dir_name)
            directory_paths.append(full_path)
    return directory_paths

real_images_path= '/research/dataset/ImageNet/ILSVRC2012/train/'
# Get all image paths from the directories
real_images_path = get_directory_paths(real_images_path)
generated_image_dirs = [
    '/research/d2/rshr/plappert/truncated_data/AFHQ/trunc_1',
    '/research/d2/rshr/plappert/truncated_data/AFHQ/trunc_0.4',
    '/research/d2/rshr/plappert/truncated_data/AFHQ/trunc_0.3',
    '/research/d2/rshr/plappert/truncated_data/AFHQ/trunc_0.2',
    '/research/d2/rshr/plappert/truncated_data/AFHQ/trunc_0.1',
    '/research/d2/rshr/plappert/truncated_data/AFHQ/trunc_0'
]
"""
generated_image_dirs = [
    '/research/d2/rshr/plappert/truncated_data/AFHQ/trunc_1',
]
# Directory to save the plots
save_dir = "/visinf/home/vimb11/masterthesis/Masterthesis/output/"

# Paths to your directories for real images
#real_images_paths = [
#    '/research/d2/rshr/plappert/ffhq/ffhq256',
#]
# Define base directory for saving features
base_feature_dir = "/research/d2/rshr/plappert/features/afhq/"
#os.makedirs(base_feature_dir, exist_ok=True)  # Ensure the directory exists

# Paths for real and generated features
#real_features_path = os.path.join(base_feature_dir, "real_features_ffhq.pt")
gen_features_paths = [os.path.join(base_feature_dir, f"gen_features_afhq_blurred_full.pt") for i in range(len(generated_image_dirs))]

# Function to save features
def save_features(features, path):
    torch.save(features, path)
    print(f"Features saved at {path}")

# Function to load features
def load_features(path):
    features = torch.load(path)
    print(f"Features loaded from {path}")
    return features

# Custom dataset class
class ImageFolderWithoutClass(Dataset):
    def __init__(self, roots, transform=None, sample_size=4000, blur_percentage=0):
        self.roots = roots if isinstance(roots, list) else [roots]
        self.transform = transform
        self.sample_size = sample_size
        self.blur_percentage = blur_percentage

        # Get all image paths from multiple directories
        self.image_paths = []
        for root in self.roots:
            self.image_paths.extend([os.path.join(root, f) for f in os.listdir(root) if os.path.isfile(os.path.join(root, f))])

        # Randomly sample images if there are more than sample_size images
        if len(self.image_paths) > self.sample_size:
            self.image_paths = random.sample(self.image_paths, self.sample_size)

        # Determine which images to blur
        self.blur_indices = set(random.sample(range(len(self.image_paths)), int(self.blur_percentage * len(self.image_paths))))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except (OSError, UnidentifiedImageError, IOError):
            image = Image.new('RGB', (256, 256), (0, 0, 0))  # Black image if corrupted
        
        if idx in self.blur_indices:
            image = image.filter(ImageFilter.GaussianBlur(radius=5))

        if self.transform:
            image = self.transform(image)
        return image, 0

# Define transformation
transform = transforms.Compose([
    transforms.Resize((299, 299)),  # InceptionV3 input size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load real dataset
#real_dataset = ImageFolderWithoutClass(roots=real_images_paths, transform=transform, sample_size=8000)
#real_loader = DataLoader(real_dataset, batch_size=32, shuffle=False)

# Load generated datasets with blurring
blur_percentages = [1]
gen_datasets = [ImageFolderWithoutClass(roots=gen_dir, transform=transform, sample_size=3000, blur_percentage=blur) 
                for gen_dir, blur in zip(generated_image_dirs, blur_percentages)]
gen_loaders = [DataLoader(gen_dataset, batch_size=32, shuffle=False) for gen_dataset in gen_datasets]

# Initialize the model
model = models.inception_v3(pretrained=True)
model.fc = torch.nn.Identity()
model.eval()
model = model.cuda()

def extract_features(loader):
    features = []
    with torch.no_grad():
        for batch, _ in loader:
            batch = batch.cuda()
            feat = model(batch)
            features.append(feat.cpu())
    return torch.cat(features)

# Extract, save, and load features for real images
#real_features = extract_features(real_loader)
#save_features(real_features, real_features_path)

# Extract, save, and load features for generated images
gen_features_list = []
for loader, save_path in zip(gen_loaders, gen_features_paths):
    features = extract_features(loader)
    save_features(features, save_path)
    gen_features_list.append(features)  # Append to list for immediate use
