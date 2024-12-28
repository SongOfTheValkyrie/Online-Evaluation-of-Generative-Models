"""
import os
import random
from PIL import Image, ImageFilter

class ImageFolderWithoutClass:
    def __init__(self, roots, output_dir, sample_size=4, blur_percentage=100):
        self.roots = roots if isinstance(roots, list) else [roots]
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # Gather all image paths from the directory
        self.image_paths = [os.path.join(root, f) for root in self.roots for f in os.listdir(root) if f.endswith(('.jpg', '.png'))]

        # Sample a specific number of images if the directory contains more than needed
        if len(self.image_paths) > sample_size:
            self.image_paths = random.sample(self.image_paths, sample_size)

        # Determine which images to blur (here, all selected images will be blurred)
        self.blur_indices = set(random.sample(range(len(self.image_paths)), int(blur_percentage / 100 * len(self.image_paths))))

    def process_images(self):
        for idx, img_path in enumerate(self.image_paths):
            file_name = os.path.basename(img_path)
            try:
                image = Image.open(img_path).convert('RGB')

                # Save the unblurred image
                unblurred_path = os.path.join(self.output_dir, f"unblurred_{file_name}")
                image.save(unblurred_path)

                # Apply Gaussian blur and save the blurred image
                if idx in self.blur_indices:
                    blurred_image = image.filter(ImageFilter.GaussianBlur(radius=5))
                    blurred_path = os.path.join(self.output_dir, f"blurred_{file_name}")
                    blurred_image.save(blurred_path)

            except IOError:
                print(f"Failed to process image {file_name}")

# Define input and output directories
input_dir = '/research/d2/rshr/plappert/truncated_data/FFHQ/trunc_1'
output_dir = '/research/d2/rshr/plappert/ffhq/images'

# Initialize and use the dataset processor
dataset = ImageFolderWithoutClass(roots=[input_dir], output_dir=output_dir)
dataset.process_images()

print("Images processed and saved.")


"""
import cv2
import numpy as np
import os

def save_blurred_and_unblurred_frames(video_path, output_dir, frame_indices, kernel_size=(5, 5)):
    """
    Load a video, apply Gaussian blur to selected frames, and save both blurred and unblurred versions of those frames.

    Parameters:
    - video_path (str): Path to the video file.
    - output_dir (str): Directory to save the example frames.
    - frame_indices (list): Indices of frames to save after blurring.
    - kernel_size (tuple): Size of the Gaussian kernel for blurring.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Check if the current frame is one of the specified indices
        if count in frame_indices:
            # Apply Gaussian blur to the frame
            blurred_frame = cv2.GaussianBlur(frame, kernel_size, 0)

            # Save the unblurred frame
            unblurred_frame_path = os.path.join(output_dir, f"unblurred_frame_{count:03d}_fenc.png")
            cv2.imwrite(unblurred_frame_path, frame)
            print(f"Saved unblurred frame at index {count} to {unblurred_frame_path}")

            # Save the blurred frame
            blurred_frame_path = os.path.join(output_dir, f"blurred_frame_{count:03d}_fenc.png")
            cv2.imwrite(blurred_frame_path, blurred_frame)
            print(f"Saved blurred frame at index {count} to {blurred_frame_path}")
            
            saved_count += 1

        count += 1
    
    cap.release()
    print(f"Processed {count} frames and saved {saved_count * 2} frames (blurred and unblurred).")

# Path to the video file and the directory to save the images
video_path = '/research/d2/rshr/plappert/generated-videos/generated/truncated/trunc_0.4/video_20241203_0319_27_21.avi'
output_dir = '/research/d2/rshr/plappert/generated-videos/generated/truncated/exampleframes'

# Specify the indices of frames to save
frame_indices = [10]  # Modify as needed based on the video content and your requirements

# Apply Gaussian blur and save frames
save_blurred_and_unblurred_frames(video_path, output_dir, frame_indices, kernel_size=(25, 25))

