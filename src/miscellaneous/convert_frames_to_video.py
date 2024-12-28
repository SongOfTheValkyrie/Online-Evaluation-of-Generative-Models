import os
import cv2

# Base directory containing all subdirectories
base_dir = "/research/d2/rshr/plappert/Taichi/dataset/Taichi-HD/taichi-256/frames/train"
save_dir = "/research/d2/rshr/plappert/Taichi/dataset/Taichi-HD/taichi-256/videos"

# Ensure save directory exists
os.makedirs(save_dir, exist_ok=True)

# Iterate through each subdirectory in base_dir
for subdir in os.listdir(base_dir):
    subdir_path = os.path.join(base_dir, subdir)

    # Check if it's a directory
    if os.path.isdir(subdir_path):
        print(f"Processing frames in: {subdir_path}")

        # Get the list of frame files (sorted)
        frames = sorted(
            [os.path.join(subdir_path, f) for f in os.listdir(subdir_path) if f.endswith(".jpg") or f.endswith(".png")]
        )

        if not frames:
            print(f"No frames found in {subdir_path}. Skipping...")
            continue

        # Determine video output path in save_dir
        output_video = os.path.join(save_dir, f"{subdir}.avi")

        # Read the first frame to determine frame size
        first_frame = cv2.imread(frames[0])
        height, width, layers = first_frame.shape
        size = (width, height)

        # Initialize VideoWriter
        out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'XVID'), 30, size)

        # Add frames to the video
        for frame_file in frames:
            frame = cv2.imread(frame_file)
            out.write(frame)

        out.release()
        print(f"Video saved as {output_video}")
