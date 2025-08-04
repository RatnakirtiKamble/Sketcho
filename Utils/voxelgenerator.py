import numpy as np
import trimesh 
import os
import multiprocessing
from tqdm import tqdm

# --- Configuration ---
OBJ_DIR = "./Objects"
VOXEL_DIR = "./Voxels"
RESOLUTION = 64
FOLDERS = [
'xbox'
]

def process_single_file(obj_full_path):
    """
    Worker function to process one .obj file.
    This version includes clipping to prevent broadcast errors.
    """
    try:
        # Create the output path based on the input path
        parts = obj_full_path.split(os.sep)
        folder, split, obj_file = parts[-3], parts[-2], parts[-1]
        
        output_dir = os.path.join(VOXEL_DIR, folder, split)
        os.makedirs(output_dir, exist_ok=True)
        
        output_filename = os.path.splitext(obj_file)[0] + '.npy'
        output_path = os.path.join(output_dir, output_filename)

        # Voxelization
        mesh = trimesh.load(obj_full_path, force='mesh')
        pitch = max(mesh.extents) / (RESOLUTION - 1)
        voxel_matrix_tight = mesh.voxelized(pitch=pitch).matrix.astype(np.uint8)
        
        # --- NEW: Clipping and Robust Pasting Logic ---
        
        # 1. Create the empty fixed-size grid
        fixed_grid = np.zeros((RESOLUTION, RESOLUTION, RESOLUTION), dtype=np.uint8)
        
        # 2. Determine the shape of the source grid to be pasted
        source_shape = voxel_matrix_tight.shape
        
        # 3. Clip the source and destination shapes to ensure they fit
        clipped_shape = np.minimum(source_shape, fixed_grid.shape)
        
        # 4. Create views (slices) of the source and destination grids
        source_view = voxel_matrix_tight[
            0:clipped_shape[0], 
            0:clipped_shape[1], 
            0:clipped_shape[2]
        ]
        
        start_indices = (np.array(fixed_grid.shape) - clipped_shape) // 2
        
        dest_view = fixed_grid[
            start_indices[0] : start_indices[0] + clipped_shape[0],
            start_indices[1] : start_indices[1] + clipped_shape[1],
            start_indices[2] : start_indices[2] + clipped_shape[2]
        ]
        
        # 5. Paste the clipped source view into the destination view
        dest_view[:] = source_view
        
        np.save(output_path, fixed_grid)
        return f"Converted: {output_path}"

    except Exception as e:
        return f"Error processing {obj_full_path}: {e}"

if __name__ == "__main__":
    # 1. Collect a list of all .obj files to process
    all_obj_files = []
    for folder in FOLDERS:
        for split in ("train", "test"):
            input_dir = os.path.join(OBJ_DIR, folder, split)
            if os.path.exists(input_dir):
                for obj_file in os.listdir(input_dir):
                    if obj_file.endswith('.obj'):
                        all_obj_files.append(os.path.join(input_dir, obj_file))

    print(f"Found {len(all_obj_files)} .obj files to process.")

    # 2. Use a multiprocessing Pool to process files in parallel
    # This will use all available CPU cores by default
    with multiprocessing.Pool(processes=4) as pool:
        for result in tqdm(pool.imap_unordered(process_single_file, all_obj_files, chunksize=10), total=len(all_obj_files)):
            if "Error" in result:
                print(result)
    
    print("Voxelization complete.")  