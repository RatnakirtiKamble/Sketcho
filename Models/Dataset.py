import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2

class SDFDataset(Dataset):
    def __init__(self, manifest_path, sketch_transform=None):
        self.manifest = pd.read_csv(manifest_path)
        self.sketch_transform = sketch_transform
        self.views = ['front_view', 'top_view', 'side_view']

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]
        
        # --- 1. Load and process the three sketch views ---
        sketch_paths = [row[view] for view in self.views]
        sketches = []
        for path in sketch_paths:
            # Load original render
            pil_image = Image.open(path).convert('L')
            np_image = np.array(pil_image)
            # Convert to edge map
            inverted_image = cv2.bitwise_not(np_image)
            edges = cv2.Canny(inverted_image, threshold1=100, threshold2=200)
            edges_on_white = cv2.bitwise_not(edges)
            processed_pil = Image.fromarray(edges_on_white)
            sketches.append(processed_pil)

        # Apply torchvision transforms
        if self.sketch_transform:
            sketches = [self.sketch_transform(s) for s in sketches]
        
        # --- 2. Load the corresponding SDF data ---
        # Update path to point to the new SDF_Data directory
        sdf_path = row['source_sdf']
        
        sdf_data = np.load(sdf_path)
        points = torch.from_numpy(sdf_data['points'])
        sdf_values = torch.from_numpy(sdf_data['sdf'])

        return sketches[0], sketches[1], sketches[2], points, sdf_values