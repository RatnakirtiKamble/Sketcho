import torch
import numpy as np
import trimesh
import cv2
from PIL import Image
from torchvision import transforms
import argparse
import os

# Import your new MVCNN model
from Models.Model_MVCNN import MVCNN
from skimage.measure import marching_cubes

def preprocess_image(image_path, transform):
    """
    Loads a single image, converts it to a black-on-white edge map,
    and applies the necessary transforms.
    """
    # Load the original rendered image
    pil_image = Image.open(image_path).convert('L')
    np_image = np.array(pil_image)

    # Apply Canny edge detection to get black edges on a white background
    inverted_image = cv2.bitwise_not(np_image)
    edges = cv2.Canny(inverted_image, threshold1=100, threshold2=200)
    edges_on_white = cv2.bitwise_not(edges)
    
    # Convert back to PIL Image to apply torchvision transforms
    processed_pil = Image.fromarray(edges_on_white)
    
    return transform(processed_pil)


def generate_3d_model(checkpoint_path, front_path, top_path, side_path, output_path):
    """
    Loads a trained MVCNN checkpoint and generates a 3D mesh from three input views.
    """
    # --- 1. Setup and Model Loading ---
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")

    # Instantiate the new MVCNN model
    model = MVCNN().to(DEVICE)
    # Load the state dictionary from the saved checkpoint dictionary
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # --- 2. Preprocess Input Sketches ---
    # These transforms must match the validation transforms from training
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    print("Preprocessing input views...")
    try:
        front_tensor = preprocess_image(front_path, val_transforms).unsqueeze(0).to(DEVICE)
        top_tensor = preprocess_image(top_path, val_transforms).unsqueeze(0).to(DEVICE)
        side_tensor = preprocess_image(side_path, val_transforms).unsqueeze(0).to(DEVICE)
    except FileNotFoundError as e:
        print(f"Error: Could not find an input image. {e}")
        return

    # --- 3. Run Inference to Get Voxel Grid ---
    print("Generating 128x128x128 voxel grid...")
    with torch.no_grad():
        # Pass the views as a tuple to the model
        voxel_logits = model((front_tensor, top_tensor, side_tensor))
        voxel_probs = torch.sigmoid(voxel_logits)
        
        # NOTE: You may need to tune this threshold
        threshold = 0.4
        voxel_grid = (voxel_probs > threshold).squeeze().cpu().numpy()

    print(f"Generated a grid with {voxel_grid.sum()} filled voxels.")

    # --- 4. Convert Voxel Grid to Mesh ---
    print("Converting to mesh using Marching Cubes...")
    try:
        vertices, faces, normals, values = marching_cubes(voxel_grid, level=0.5)
    except (ValueError, RuntimeError) as e:
        print(f"Could not generate mesh. Error: {e}")
        return

    if len(vertices) == 0:
        print("Could not generate mesh because no surface was found (the voxel grid might be empty).")
        return

    # --- 5. Save the Mesh as an .obj File ---
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mesh.export(output_path)
    print(f"Successfully saved 3D model to {output_path}")


if __name__ == "__main__":
    # parser = argparse.ArgumentParser(description="Generate a 3D model from three sketch views using a trained MVCNN.")
    # parser.add_argument("checkpoint", type=str, help="Path to the trained model checkpoint (.pth file).")
    # parser.add_argument("front_view", type=str, help="Path to the front view render image.")
    # parser.add_argument("top_view", type=str, help="Path to the top view render image.")
    # parser.add_argument("side_view", type=str, help="Path to the side view render image.")
    # parser.add_argument("output", type=str, help="Path to save the output .obj file (e.g., ./output/model.obj).")
    # args = parser.parse_args()
    
    generate_3d_model("checkpoints_mvcnn/model_epoch_36.pth", "sketches/lamp/test/lamp_0131_top.png", "sketches/lamp/test/lamp_0131_side.png", "sketches/lamp/test/lamp_0131_front.png", "Output/lamp.obj")