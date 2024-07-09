import sys
import torch
from PIL import Image
import numpy as np
import os
import pickle

# Add the path to the StudioGAN module
sys.path.append('/visinf/home/vimb11/masterthesis/Masterthesis/PyTorch-StudioGAN/src')
# Import the function to load models
from models.model import load_generator_discriminator
import utils.ops as ops  # Importing ops

model_file_paths = ['/fastdata/vimb11/PyTorch-StudioGAN/studiogan_official_ckpt/Efficient-AFHQ-V2-256/AFHQv2-BigGAN-256Res-ADA-train-2022_02_28_14_07_02/model=G-best-weights-step=182000.pth']

try:
    checkpoint = torch.load(model_file_paths[0], map_location='cpu')
    print("Model file loaded successfully")
except Exception as e:
    print(f"Failed to load model file: {e}")

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)


# Configuration classes as defined in the provided code
class DataConfig:
    def __init__(self, img_size, img_channels, num_classes, name):
        self.img_size = img_size
        self.img_channels = img_channels
        self.num_classes = num_classes
        self.name = name

class OptimizationConfig:
    def __init__(self, batch_size, acml_steps, total_steps):
        self.batch_size = batch_size
        self.acml_steps = acml_steps
        self.total_steps = total_steps

class ModelConfig:
    def __init__(self, backbone, z_dim, g_shared_dim, apply_g_ema, g_ema_decay, g_cond_mtd, d_cond_mtd, aux_cls_type, d_embed_dim, normalize_d_embed, info_type, g_conv_dim, d_conv_dim, apply_attn, attn_g_loc, attn_d_loc, g_init, d_init, g_depth, d_depth, info_num_discrete_c, info_dim_discrete_c, info_num_conti_c, g_info_injection, apply_d_sn, g_ema_start):
        self.backbone = backbone
        self.z_dim = z_dim
        self.g_shared_dim = g_shared_dim
        self.apply_g_ema = apply_g_ema
        self.g_ema_decay = g_ema_decay
        self.g_cond_mtd = g_cond_mtd
        self.d_cond_mtd = d_cond_mtd
        self.aux_cls_type = aux_cls_type
        self.d_embed_dim = d_embed_dim
        self.normalize_d_embed = normalize_d_embed
        self.info_type = info_type
        self.g_conv_dim = g_conv_dim
        self.d_conv_dim = d_conv_dim
        self.apply_attn = apply_attn
        self.attn_g_loc = attn_g_loc
        self.attn_d_loc = attn_d_loc
        self.g_init = g_init
        self.d_init = d_init
        self.g_depth = g_depth
        self.d_depth = d_depth
        self.info_num_discrete_c = info_num_discrete_c
        self.info_dim_discrete_c = info_dim_discrete_c
        self.info_num_conti_c = info_num_conti_c
        self.g_info_injection = g_info_injection
        self.apply_d_sn = apply_d_sn
        self.g_ema_start = g_ema_start

class StyleGANConfig:
    def __init__(self, mapping_network, cond_type, d_architecture, d_epilogue_mbstd_group_size):
        self.mapping_network = mapping_network
        self.cond_type = cond_type
        self.d_architecture = d_architecture
        self.d_epilogue_mbstd_group_size = d_epilogue_mbstd_group_size

class RunConfig:
    def __init__(self, pretrained_weights, mixed_precision):
        self.pretrained_weights = pretrained_weights
        self.mixed_precision = mixed_precision

class Modules:
    def __init__(self):
        self.g_linear = ops.linear
        self.g_conv2d = ops.conv2d
        self.g_bn = ops.batchnorm_2d
        self.g_act_fn = torch.nn.ReLU()
        self.d_linear = ops.linear
        self.d_conv2d = ops.conv2d
        self.d_bn = ops.batchnorm_2d
        self.d_act_fn = torch.nn.LeakyReLU(0.2)
        self.d_embedding = torch.nn.Embedding

# Function to generate samples from a given model
def generate_samples(data_config, optimization_config, model_config, stylegan_config, run_config, num_samples=20):
    modules = Modules()
    # Load pretrained model
    Gen, _, _, _, _, _, _, _ = load_generator_discriminator(
        DATA=data_config,
        OPTIMIZATION=optimization_config,
        MODEL=model_config,
        STYLEGAN=stylegan_config,
        MODULES=modules,
        RUN=run_config,
        device=device,
        logger=None
    )

    # Check if the checkpoint file exists and print its size
    if os.path.exists(run_config.pretrained_weights):
        file_size = os.path.getsize(run_config.pretrained_weights)
        print(f"Checkpoint file found: {run_config.pretrained_weights}, size: {file_size} bytes")
    else:
        print(f"Checkpoint file not found: {run_config.pretrained_weights}")
        return None

    try:
        # Load the pretrained weights with weights_only=True
        checkpoint = torch.load(run_config.pretrained_weights, map_location=device, weights_only=True)
        Gen.load_state_dict(checkpoint, strict=False)
    except (EOFError, pickle.UnpicklingError, KeyError) as e:
        print(f"Error loading checkpoint: {e}")
        return None

    # Set the model to evaluation mode
    Gen.eval()

    # Generate random noise
    z = torch.randn(num_samples, model_config.z_dim).to(device)
    labels = torch.randint(0, data_config.num_classes, (num_samples,)).to(device)  # Generate random labels

    # Generate samples
    with torch.no_grad():
        samples = Gen(z, labels)

    return samples

# Create configuration objects
data_config = DataConfig(img_size=256, img_channels=3, num_classes=3, name="AFHQv2")  # Adjust based on your dataset
optimization_config = OptimizationConfig(batch_size=64, acml_steps=1, total_steps=10000)
model_config = ModelConfig(
    backbone='big_resnet',  # Adjusted to BigGAN
    z_dim=140,  # Adjusted z_dim to be divisible by the number of blocks + 1 (7)
    g_shared_dim=128,  # Example shared dimension size for BigGAN
    apply_g_ema=True, 
    g_ema_decay=0.999, 
    g_cond_mtd="cAdaIN", 
    d_cond_mtd="cAdaIN", 
    aux_cls_type=None, 
    d_embed_dim=128,  # Example embedding dimension
    normalize_d_embed=False,
    info_type="discrete",  # Add appropriate info type
    g_conv_dim=64,  # Example convolution dimension for the generator
    d_conv_dim=64,  # Example convolution dimension for the discriminator
    apply_attn=True,  # Apply attention mechanism
    attn_g_loc=[1, 2],  # Attention location layers for generator
    attn_d_loc=[1, 2],  # Attention location layers for discriminator
    g_init='ortho',  # Initialization method for generator
    d_init='ortho',  # Initialization method for discriminator
    g_depth=2,  # Depth of the generator network
    d_depth=2,  # Depth of the discriminator network
    info_num_discrete_c=10,  # Example number of discrete categories
    info_dim_discrete_c=1,  # Example dimension of discrete categories
    info_num_conti_c=0,  # Example number of continuous categories
    g_info_injection="concat",  # Example info injection method
    apply_d_sn=True,  # Apply spectral normalization in discriminator
    g_ema_start=10000  # Example start iteration for EMA
)
stylegan_config = StyleGANConfig(mapping_network=8, cond_type=['cAdaIN'], d_architecture='resnet', d_epilogue_mbstd_group_size=4)

# Loop through each model and generate samples
all_samples = []
for model_path in model_file_paths:
    run_config = RunConfig(pretrained_weights=model_path, mixed_precision=False)
    samples = generate_samples(data_config, optimization_config, model_config, stylegan_config, run_config, num_samples=20)
    if samples is not None:
        all_samples.append(samples)

# Save samples to disk
def save_samples(samples, output_dir, model_index):
    os.makedirs(output_dir, exist_ok=True)
    samples = samples.cpu().numpy().transpose(0, 2, 3, 1)  # Convert to (N, H, W, C)
    for i, sample in enumerate(samples):
        img = (sample * 255).astype(np.uint8)
        Image.fromarray(img).save(f'{output_dir}/model_{model_index}_sample_{i}.png')

# Save samples
output_dir = '/fastdata/vimb11/generated_samples'
for i, samples in enumerate(all_samples):
    save_samples(samples, output_dir, i)
