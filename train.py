import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import pandas as pd
from torchvision import transforms

# Import your custom Dataset and Model classes
from Utils.dataset import SketchVoxelDataset
from Models.Model import SketchToVoxel

if __name__ == "__main__":
    # --- Hyperparameters and Configuration ---
    MANIFEST_PATH = './Annotations/sketchToVoxel.csv'
    LEARNING_RATE = 0.001
    BATCH_SIZE = 16
    EPOCHS = 50
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    CHECKPOINT_DIR = "./checkpoints"

    print(f"Using device: {DEVICE}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # --- 1. Data Loading ---

    # 3. ADDED AUGMENTATION & 4. NORMALIZATION
    image_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)), # Data Augmentation
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)) # Normalize to [-1, 1]
    ])
    
    # Validation transforms should not have augmentation
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])


    # Create Datasets for training and testing
    full_dataset = pd.read_csv(MANIFEST_PATH)
    train_manifest = full_dataset[full_dataset['split'] == 'train']
    test_manifest = full_dataset[full_dataset['split'] == 'test']

    train_manifest.to_csv('train_manifest.csv', index=False)
    test_manifest.to_csv('test_manifest.csv', index=False)

    train_dataset = SketchVoxelDataset(
        manifest_path='train_manifest.csv', 
        sketch_transform=image_transforms
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

    test_dataset = SketchVoxelDataset(
        manifest_path='test_manifest.csv', 
        sketch_transform=val_transforms
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)


    # --- 2. Model, Loss, and Optimizer ---

    model = SketchToVoxel().to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    # 2. ADDED REGULARIZATION
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)


    # --- 3. Training Loop ---

    for epoch in range(EPOCHS):
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        
        for sketches, voxels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            sketches, voxels = sketches.to(DEVICE), voxels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(sketches)
            loss = criterion(outputs, voxels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        avg_train_loss = running_loss / len(train_loader)
        
        # 1. ADDED VALIDATION LOSS CALCULATION
        # --- Validation Phase ---
        model.eval()
        running_val_loss = 0.0
        
        with torch.no_grad():
            for sketches, voxels in tqdm(test_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
                sketches, voxels = sketches.to(DEVICE), voxels.to(DEVICE)
                
                outputs = model(sketches)
                loss = criterion(outputs, voxels)
                running_val_loss += loss.item()
                
        avg_val_loss = running_val_loss / len(test_loader)
        
        # --- Print Losses and Save Checkpoint ---
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"model_epoch_{epoch+1}.pth")
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_train_loss,
            'val_loss': avg_val_loss
        }, checkpoint_path)
        print(f"Checkpoint saved.")

    print("Finished Training")