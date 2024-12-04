import numpy as np
import os
import cv2
import random

def blur_video_frames(video, kernel_size=(5, 5)):
    """
    Apply Gaussian blur to all frames in a video.
    
    Parameters:
    - video (np.ndarray): A video with shape (frames, height, width, channels).
    - kernel_size (tuple): Size of the Gaussian kernel.
    
    Returns:
    - np.ndarray: Blurred video.
    """
    blurred_video = []
    for frame in video:
        blurred_frame = cv2.GaussianBlur(frame, kernel_size, 0)  # Apply Gaussian blur
        blurred_video.append(blurred_frame)
    return np.array(blurred_video)

def blur_percentage_of_videos(input_dir, output_dir, percentage, kernel_size=(5, 5)):
    """
    Blur a percentage of videos in the directory.
    
    Parameters:
    - input_dir (str): Path to the directory containing `.npy` video files.
    - output_dir (str): Path to save the blurred video files.
    - percentage (float): Percentage of videos to blur (0 to 100).
    - kernel_size (tuple): Size of the Gaussian kernel for blurring.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    video_files = [f for f in os.listdir(input_dir) if f.endswith('.npy')]
    num_to_blur = int(len(video_files) * (percentage / 100))
    files_to_blur = random.sample(video_files, num_to_blur)
    
    for video_file in video_files:
        video_path = os.path.join(input_dir, video_file)
        video_data = np.load(video_path)
        print(f"Processing {video_file}, Shape: {video_data.shape}")
        
        if video_file in files_to_blur:
            print(f"Blurring video: {video_file}")
            blurred_video = blur_video_frames(video_data, kernel_size)
            np.save(os.path.join(output_dir, video_file), blurred_video)
        else:
            # Save the original video
            np.save(os.path.join(output_dir, video_file), video_data)

    print(f"Blurred {num_to_blur} out of {len(video_files)} videos.")

# Example usage
input_dir = '/research/d2/rshr/plappert/generated-videos/generated/videos/all_classes'
output_dir = '/research/d2/rshr/plappert/generated-videos/generated/videos/blurred_0_7'
percentage = 70  # Blur 20% of videos
kernel_size = (25, 25)  # Gaussian blur kernel size

blur_percentage_of_videos(input_dir, output_dir, percentage, kernel_size)
