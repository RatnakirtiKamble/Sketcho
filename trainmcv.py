import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import pandas as pd
from torchvision import transforms
import argparse

from Models.Dataset import SDFDataset
from Models.Model import SDFModel

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SDF Model")
    parser.add_argument("--voxel_checkpoint", type=str, required=True, help="Path to pre-trained voxel MVCNN checkpoint to load encoder weights from.")
    args = parser.parse_args()

    # --- Configuration ---
    MANIFEST_PATH = './Annotations/sketchToSDF.csv'
    LEARNING_RATE = 1e-4 # Standard LR for fine-tuning with Adam
    BATCH_SIZE = 8
    EPOCHS = 200 # SDF models can benefit from longer training
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    CHECKPOINT_DIR = "./checkpoints_sdf"

    print(f"Using device: {DEVICE}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # --- Data Loading ---
    image_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    # No data augmentation on validation set
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # Splitting manifest
    full_dataset = pd.read_csv(MANIFEST_PATH)
    train_manifest = full_dataset[full_dataset['split'] == 'train']
    test_manifest = full_dataset[full_dataset['split'] == 'test']
    train_manifest.to_csv('train_manifest_sdf.csv', index=False)
    test_manifest.to_csv('test_manifest_sdf.csv', index=False)

    # Use the new SDFDataset
    train_dataset = SDFDataset(manifest_path='train_manifest_sdf.csv', sketch_transform=image_transforms)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    test_dataset = SDFDataset(manifest_path='test_manifest_sdf.csv', sketch_transform=val_transforms)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # --- Model, Loss, and Optimizer ---
    model = SDFModel().to(DEVICE)
    
    # --- Transfer Learning: Load weights from your trained voxel encoder ---
    print(f"Loading pre-trained encoder weights from: {args.voxel_checkpoint}")
    voxel_checkpoint = torch.load(args.voxel_checkpoint, map_location=DEVICE)
    # Create a new dictionary with only the encoder and projector weights
    encoder_weights = {k: v for k, v in voxel_checkpoint['model_state_dict'].items() if k.startswith('encoder') or k.startswith('projector')}
    model.load_state_dict(encoder_weights, strict=False) # strict=False allows loading a partial model
    print("Encoder weights loaded successfully.")

    # Use L1 Loss for SDF regression, clamping values for stability
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    
    # --- Training Loop ---
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for front, top, side, points, sdfs in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            views = [v.to(DEVICE) for v in (front, top, side)]
            points, sdfs = points.to(DEVICE), sdfs.to(DEVICE)
            
            optimizer.zero_grad()
            predicted_sdfs = model(views, points)
            
            # Clamp SDF values for a more stable loss, as recommended in many papers
            predicted_sdfs_clamped = torch.clamp(predicted_sdfs, -0.1, 0.1)
            sdfs_clamped = torch.clamp(sdfs.unsqueeze(-1), -0.1, 0.1)
            
            loss = criterion(predicted_sdfs_clamped, sdfs_clamped)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        avg_train_loss = running_loss / len(train_loader)
        
        # Validation loop
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for front, top, side, points, sdfs in tqdm(test_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
                views = [v.to(DEVICE) for v in (front, top, side)]
                points, sdfs = points.to(DEVICE), sdfs.to(DEVICE)
                
                predicted_sdfs = model(views, points)
                
                predicted_sdfs_clamped = torch.clamp(predicted_sdfs, -0.1, 0.1)
                sdfs_clamped = torch.clamp(sdfs.unsqueeze(-1), -0.1, 0.1)
                
                loss = criterion(predicted_sdfs_clamped, sdfs_clamped)
                running_val_loss += loss.item()
        
        avg_val_loss = running_val_loss / len(test_loader)
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
        
        # Save checkpoint
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_train_loss,
            'val_loss': avg_val_loss
        }, os.path.join(CHECKPOINT_DIR, f"model_epoch_{epoch+1}.pth"))
        print("Checkpoint saved.")

    print("Finished Training")