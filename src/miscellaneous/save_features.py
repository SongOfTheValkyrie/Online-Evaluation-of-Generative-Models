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
