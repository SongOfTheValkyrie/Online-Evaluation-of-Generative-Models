import cv2
import os

# Base directory containing all subdirectories
base_dir = "/research/d2/rshr/plappert/timelapse/sky_timelapse/sky_train"

# Iterate through each subdirectory in base_dir
for subdir in os.listdir(base_dir):
    subdir_path = os.path.join(base_dir, subdir)

    # Check if it's a directory
    if os.path.isdir(subdir_path):
        # Look for subdirectories inside this directory
        for nested_dir in os.listdir(subdir_path):
            nested_dir_path = os.path.join(subdir_path, nested_dir)

            if os.path.isdir(nested_dir_path):
                print(f"Processing frames in: {nested_dir_path}")

                # Get the list of frame files (sorted)
                frames = sorted(
                    [os.path.join(nested_dir_path, f) for f in os.listdir(nested_dir_path) if f.endswith(".jpg") or f.endswith(".png")]
                )

                if not frames:
                    print(f"No frames found in {nested_dir_path}. Skipping...")
                    continue

                # Determine video output path
                output_video = os.path.join(base_dir, f"{subdir}_{nested_dir}.avi")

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

