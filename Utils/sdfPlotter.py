import os
import numpy as np
import pyvista as pv

INPUT_DIR = "./Data/SDF_Fixed"   # folder with .npz files
OUTPUT_DIR = "./Data/OBJ_out"             # folder to save objs
EPSILON = 0.01                            # surface threshold

os.makedirs(OUTPUT_DIR, exist_ok=True)

def sdf_to_obj(npz_file, out_file):
    data = np.load(npz_file)
    points = data["points"].astype(np.float32)
    sdf = data["sdf"].astype(np.float32)

    # Extract near-surface points
    mask = np.abs(sdf) < EPSILON
    surface_points = points[mask]

    if len(surface_points) < 50:
        print(f"[WARN] Too few points in {npz_file}, skipping.")
        return

    # Build point cloud
    cloud = pv.PolyData(surface_points)

    # Reconstruct surface with Delaunay
    mesh = cloud.delaunay_3d(alpha=0.05)
    surf = mesh.extract_surface()

    # Save mesh
    surf.save(out_file)
    print(f"[OK] Saved {out_file}")

def main():
    fname="bookshelf.npz"
    in_file = os.path.join(INPUT_DIR, fname)
    out_file = os.path.join(OUTPUT_DIR, fname.replace(".npz", ".obj"))
    sdf_to_obj(in_file, out_file)

if __name__ == "__main__":
    main()
