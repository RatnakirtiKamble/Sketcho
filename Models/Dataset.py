import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2

class MVDataset(Dataset):
    def __init__(self, manifest_path, sketch_transform=None):
        self.manifest = pd.read_csv(manifest_path)
        self.sketch_transform = sketch_transform
        self.views = ['front_view', 'top_view', 'side_view']

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[[idx]].squeeze() # Get a Series
        sketch_paths = [row['front_view'], row['top_view'], row['side_view']]
        sketches_pil = [Image.open(p).convert('L') for p in sketch_paths]
        sketches_np = [np.array(s) for s in sketches_pil] # Convert to numpy for OpenCV

        processed_sketches = []
        for sketch_np in sketches_np:
            # Assuming black background, so invert first to get white object on black
            inverted_sketch = cv2.bitwise_not(sketch_np)

            # Apply Canny edge detection
            edges = cv2.Canny(inverted_sketch, threshold1=100, threshold2=200) # Adjust thresholds

            # Invert again to get black edges on white
            edges_on_white = cv2.bitwise_not(edges)

            # Convert back to PIL Image
            processed_sketches.append(Image.fromarray(edges_on_white))

        if self.sketch_transform:
            processed_sketches = [self.sketch_transform(s) for s in processed_sketches]

        voxel_path = row['source_voxel']
        voxel_grid = np.load(voxel_path)
        voxel_tensor = torch.from_numpy(voxel_grid).float().unsqueeze(0)

        return processed_sketches[0], processed_sketches[1], processed_sketches[2], voxel_tensor