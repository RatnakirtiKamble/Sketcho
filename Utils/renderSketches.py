import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import cv2
from perlin_noise import PerlinNoise
from scipy.ndimage import map_coordinates
import multiprocessing

# --- TUNABLE PARAMETERS ---
# How "detailed" the wiggles are. Higher numbers mean more frequent zig-zags.
OCTAVES = 6 
# How "strong" the wiggles are. Higher numbers mean more distortion.
STRENGTH = 3.0
# ---------------------------

# --- FOLDERS ---
# This should be the folder with your ORIGINAL RENDERED images (gray object on black)
SOURCE_DIR = "./Sketches" 
# A new folder to save the final augmented outlines
TARGET_DIR = "./Sketches_Augmented_Final"

# --- CORE IMAGE PROCESSING FUNCTIONS ---

def generate_noise_map(noise_generator, height, width, offset=0):
    """Generates a 2D Perlin noise map."""
    grid_y, grid_x = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    coords = np.stack([(grid_y + offset) / 100.0, (grid_x + offset) / 100.0], axis=-1)
    flat_coords = coords.reshape(-1, 2)
    noise_values = np.array([noise_generator(coord.tolist()) for coord in flat_coords])
    return noise_values.reshape(height, width).astype(np.float32)

def apply_wobble(image_np, noise_generator, strength):
    """Applies a displacement map to an image."""
    height, width = image_np.shape
    dx_map = generate_noise_map(noise_generator, height, width, offset=0)
    dy_map = generate_noise_map(noise_generator, height, width, offset=100)
    dx_map *= strength
    dy_map *= strength
    y_coords, x_coords = np.indices((height, width))
    distorted_coords = [y_coords + dy_map, x_coords + dx_map]
    wobbly_image_np = map_coordinates(image_np, distorted_coords, order=1, cval=255) # cval=255 for white background
    return wobbly_image_np.astype(np.uint8)

# --- WORKER FUNCTION FOR MULTIPROCESSING ---

def process_single_image(filepath):
    """
    Worker function that loads one render, converts it to an outline, 
    applies the wobble effect, and saves the result.
    """
    try:
        # Each worker needs its own noise generator instance
        noise_generator = PerlinNoise(octaves=OCTAVES, seed=123)

        # 1. Load original render image
        with Image.open(filepath).convert('L') as img:
            render_np = np.array(img)
        
        # 2. Perform Edge Detection to create black-on-white outline
        inverted_render = cv2.bitwise_not(render_np)
        edges = cv2.Canny(inverted_render, threshold1=100, threshold2=200)
        outline_np = cv2.bitwise_not(edges)

        # 3. Apply Wobble Effect to the new outline
        augmented_img_np = apply_wobble(outline_np, noise_generator, STRENGTH)
        
        # 4. Save the final result
        augmented_img = Image.fromarray(augmented_img_np)
        relative_path = os.path.relpath(filepath, SOURCE_DIR)
        output_path = os.path.join(TARGET_DIR, relative_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        augmented_img.save(output_path)
        
        return None # Indicate success
    except Exception as e:
        return f"Could not process file: {filepath}. Error: {e}"

# --- MAIN EXECUTION BLOCK ---

if __name__ == "__main__":
    if not os.path.isdir(SOURCE_DIR):
        print(f"Error: Directory '{SOURCE_DIR}' not found. Please check the path.")
        exit()

    # 1. Find all files to process
    all_files = []
    print(f"Searching for images in '{SOURCE_DIR}'...")
    for root, _, files in os.walk(SOURCE_DIR):
        for file in files:
            if file.endswith('.png'):
                all_files.append(os.path.join(root, file))
    
    print(f"Found {len(all_files)} files to process.")

    # 2. Set up and run the processing pool
    num_processes = max(1, multiprocessing.cpu_count() - 1)
    print(f"Starting processing with {num_processes} parallel processes...")

    with multiprocessing.Pool(processes=num_processes) as pool:
        for error_message in tqdm(pool.imap_unordered(process_single_image, all_files, chunksize=10), total=len(all_files)):
            if error_message:
                print(error_message)

    print(f"\nProcessing complete. Final images saved in '{TARGET_DIR}'.")