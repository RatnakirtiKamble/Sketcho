import torch
import numpy as np
import trimesh
from PIL import Image
from torchvision import transforms
import argparse
import os

from Models.Model import SketchToVoxel
from skimage.measure import marching_cubes

def generate_3d_model(checkpoint_path, sketch_path, output_path):
    """
    Loads a model checkpoint and generates a 3D mesh from an input sketch.
    """
    # --- 1. Setup and Model Loading ---
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")

    model = SketchToVoxel().to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # --- 2. Preprocess the Input Sketch ---
    image_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    try:
        sketch_image = Image.open(sketch_path).convert('L')
    except FileNotFoundError:
        print(f"Error: Input sketch not found at {sketch_path}")
        return

    sketch_tensor = image_transforms(sketch_image).unsqueeze(0).to(DEVICE)

    # --- 3. Run Inference and Inspect Output ---
    print("Generating voxel grid from sketch...")
    with torch.no_grad():
        voxel_logits = model(sketch_tensor)
        voxel_probs = torch.sigmoid(voxel_logits)

        # --- NEW: DEBUGGING LINES ---
        max_prob = voxel_probs.max().item()
        avg_prob = voxel_probs.mean().item()
        print(f"Max probability in output: {max_prob:.4f}")
        print(f"Average probability in output: {avg_prob:.4f}")
        # ----------------------------

        # --- NEW: LOWER THE THRESHOLD ---
        # Try a lower value if the max probability is below 0.5
        threshold = 0.25 
        print(f"Using threshold: {threshold}")
        voxel_grid = (voxel_probs > threshold).squeeze().cpu().numpy()
        # --------------------------------

    print(f"Generated a {voxel_grid.shape} binary grid with {voxel_grid.sum()} filled voxels.")

    # --- 4. Convert Voxel Grid to Mesh ---
    # (The rest of the script is the same)
    print("Converting to mesh using Marching Cubes...")
    try:
        vertices, faces, normals, values = marching_cubes(voxel_grid, level=0.5)
    except (ValueError, RuntimeError) as e:
        print(f"Could not generate mesh. Error: {e}")
        return

    if len(vertices) == 0:
        print("Could not generate mesh because no surface was found.")
        return

    # --- 5. Save the Mesh as an .obj File ---
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mesh.export(output_path)
    print(f"Successfully saved 3D model to {output_path}")

if __name__ == "__main__":
    # parser = argparse.ArgumentParser(description="Generate a 3D model from a sketch using a trained checkpoint.")
    # parser.add_argument("checkpoint", type=str, help="Path to the trained model checkpoint (.pth file).")
    # parser.add_argument("sketch", type=str, help="Path to the input sketch image.")
    # parser.add_argument("output", type=str, help="Path to save the output .obj file (e.g., ./output/model.obj).")
    # args = parser.parse_args()

    generate_3d_model("checkpoints/model_epoch_40.pth", "sketches/airplane/test/airplane_0627_top.png", "Output/airplane_0627_top.obj")