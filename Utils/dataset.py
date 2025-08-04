import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class SketchVoxelDataset(Dataset):
    def __init__(self, manifest_path, sketch_transform=None):
        """
        Args:
            manifest_path (string): Path to the csv file with annotations.
            sketch_transform (callable, optional): Optional transform to be applied on a sketch.
        """
        self.manifest = pd.read_csv(manifest_path)
        self.sketch_transform = sketch_transform
        self.views = ['front_view', 'top_view', 'side_view']

    def __len__(self):
        # The total number of items is the number of models times 3 views
        return len(self.manifest) * 3

    def __getitem__(self, idx):
        # Determine which model and which view to load for this index
        model_idx = idx // 3  # The row in the manifest
        view_idx = idx % 3    # 0 for front, 1 for top, 2 for side
        
        view_to_load = self.views[view_idx]
        
        # Get the file paths from the manifest
        row = self.manifest.iloc[model_idx]
        sketch_path = row[view_to_load]
        voxel_path = row['source_voxel']

        # --- Load Sketch ---
        sketch_image = Image.open(sketch_path).convert('L') # Convert to grayscale

        if self.sketch_transform:
            sketch_image = self.sketch_transform(sketch_image)

        # --- Load Voxel Grid ---
        voxel_grid = np.load(voxel_path)
        voxel_tensor = torch.from_numpy(voxel_grid).float().unsqueeze(0)

        return sketch_image, voxel_tensor