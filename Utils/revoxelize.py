import torch
import kaolin as kal
import open3d as o3d
import os
from tqdm import tqdm
import numpy as np

# --- Configuration ---
OBJ_DIR = "./Objects"
VOXEL_DIR = "./Voxels_128_Hybrid" # New output directory
RESOLUTION = 128
# Simplification is still a good idea for genuinely complex models
SIMPLIFICATION_THRESHOLD = 50000 
SIMPLIFICATION_TARGET = 40000    

FOLDERS = [ # Add all your folders here
    # 'airplane', 'bathtub', 'bed', 'bench', 'bookshelf', 'bottle', 'bowl', 'car', 'chair',
    # 'cone', 'cup', 
    'curtain', 'desk', 'door', 'dresser', 'flower_pot', 'glass_box',
    'guitar', 'keyboard', 'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
    'person', 'piano', 'plant', 'radio', 'range_hood', 'sink', 'sofa', 'stairs',
    'stool', 'table', 'tent', 'toilet', 'tv_stand', 'vase', 'wardrobe', 'xbox'
]

if __name__ == "__main__":
    all_obj_files = []
    # ... (code to collect all_obj_files remains the same) ...
    for folder in FOLDERS:
        for split in ("train", "test"):
            input_dir = os.path.join(OBJ_DIR, folder, split)
            if os.path.exists(input_dir):
                for obj_file in os.listdir(input_dir):
                    if obj_file.endswith('.obj'):
                        all_obj_files.append(os.path.join(input_dir, obj_file))

    print(f"Found {len(all_obj_files)} .obj files to process using HYBRID method.")
    os.makedirs(VOXEL_DIR, exist_ok=True)
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    for obj_full_path in tqdm(all_obj_files, desc="Voxelizing (Hybrid GPU/CPU)"):
        voxel_grid_np = None
        output_path = None # Define here to be accessible in except block
        try:
            # --- PRIMARY METHOD: TRY KAOLIN ON GPU ---
            mesh_o3d = o3d.io.read_triangle_mesh(obj_full_path)
            face_count = len(np.asarray(mesh_o3d.triangles))
            if face_count > SIMPLIFICATION_THRESHOLD:
                mesh_o3d = mesh_o3d.simplify_quadric_decimation(target_number_of_triangles=SIMPLIFICATION_TARGET)
            
            vertices = torch.tensor(np.asarray(mesh_o3d.vertices), dtype=torch.float32).to(DEVICE)
            faces = torch.tensor(np.asarray(mesh_o3d.triangles), dtype=torch.int64).to(DEVICE)

            verts_centered = vertices - vertices.mean(dim=0, keepdim=True)
            verts_scaled = verts_centered / torch.max(torch.abs(verts_centered))
            
            voxels = kal.ops.conversions.trianglemeshes_to_voxelgrids(
                verts_scaled.unsqueeze(0), faces, RESOLUTION
            ).squeeze(0)
            
            voxel_grid_np = voxels.cpu().numpy().astype(np.uint8)

        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            # --- FALLBACK METHOD: USE OPEN3D ON CPU ---
            torch.cuda.empty_cache()
            print(f"\nKaolin failed on {os.path.basename(obj_full_path)}. Retrying with stable Open3D CPU method...")
            try:
                mesh_o3d_fallback = o3d.io.read_triangle_mesh(obj_full_path)
                
                max_bound = mesh_o3d_fallback.get_max_bound()
                min_bound = mesh_o3d_fallback.get_min_bound()
                longest_axis_size = np.max(max_bound - min_bound)
                if longest_axis_size == 0: continue # Skip empty meshes

                voxel_size = longest_axis_size / RESOLUTION
                
                # CORRECTED LINE:
                voxel_grid_o3d = mesh_o3d_fallback.voxelize(voxel_size=voxel_size)
                
                dense_grid = np.zeros((RESOLUTION, RESOLUTION, RESOLUTION), dtype=np.uint8)
                voxel_coords = np.asarray([v.grid_index for v in voxel_grid_o3d.get_voxels()])

                if len(voxel_coords) > 0:
                    min_coords = np.min(voxel_coords, axis=0)
                    centered_coords = voxel_coords - min_coords
                    # Ensure coordinates are within bounds
                    valid_indices = np.all(centered_coords < RESOLUTION, axis=1)
                    centered_coords = centered_coords[valid_indices]
                    dense_grid[centered_coords[:, 0], centered_coords[:, 1], centered_coords[:, 2]] = 1
                
                voxel_grid_np = dense_grid
                print(f"Successfully processed {os.path.basename(obj_full_path)} with Open3D.")
            except Exception as fallback_e:
                print(f"Open3D fallback also failed on {os.path.basename(obj_full_path)}: {fallback_e}")
                continue # Skip this file completely

        except Exception as e:
            print(f"An unknown error occurred on {os.path.basename(obj_full_path)}: {e}")
            continue

        # --- Save the result from either method ---
        if voxel_grid_np is not None:
            parts = obj_full_path.split(os.sep)
            folder, split, obj_file = parts[-3], parts[-2], parts[-1]
            output_dir = os.path.join(VOXEL_DIR, folder, split)
            os.makedirs(output_dir, exist_ok=True)
            output_filename = os.path.splitext(obj_file)[0] + '.npy'
            output_path = os.path.join(output_dir, output_filename)
            np.save(output_path, voxel_grid_np)

    print("Hybrid GPU/CPU Voxelization complete.")