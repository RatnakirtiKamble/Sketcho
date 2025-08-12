import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd

from Models.Model import MVC_SIREN
from Models.Dataset import SDFSketchDataset
from Models.Util import compute_eikonal_loss

# -------------------- USER CONFIG --------------------
# SET THIS TO True to run Stage 1 (learning coarse shapes without positional encoding)
# SET THIS TO False to run Stage 2 (learning fine details with positional encoding)
IS_STAGE_1 = False

# --- Path to your BEST trained VOXEL model checkpoint ---
VOXEL_ENCODER_CHECKPOINT = "./checkpoints_mvcnn/model_epoch_36.pth" #<-- UPDATE THIS PATH IF NEEDED

# --- Stage 1 Settings (Coarse Learning) ---
if IS_STAGE_1:
    USE_POSITIONAL_ENCODING = False
    EPOCHS = 20
    OUT_DIR = "./checkpoints_stage1"
    RESUME_CHECKPOINT = None
    LR = 3e-4

# --- Stage 2 Settings (Fine-Detail Learning) ---
else:
    USE_POSITIONAL_ENCODING = True
    EPOCHS = 200
    OUT_DIR = "./checkpoints_stage2"
    # !!! IMPORTANT: After Stage 1, update this path to your best Stage 1 checkpoint !!!
    RESUME_CHECKPOINT = "./checkpoints_stage1/ckpt_epoch_5.pth" 
    LR = 5e-5

# --- Shared Settings ---
ANNOTATION_FILE = "./Annotations/sketchToSDF.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4
POINTS_PER_OBJ = 16000
LAMBDA_EIK = 0.1
VAL_SPLIT = 0.1

# --- Stability Settings ---
WARMUP_EPOCHS = 1
LR_WARMUP = 1e-6
GRADIENT_CLIP_NORM = 1.0
# -------------------- END OF CONFIG --------------------


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- Setup Dataset and Dataloaders ---
    full_dataset = SDFSketchDataset(annotations_file=ANNOTATION_FILE, num_points_per_obj=POINTS_PER_OBJ)
    train_items = [i for i, item in enumerate(full_dataset.items) if item['split'] == 'train']
    test_items = [i for i, item in enumerate(full_dataset.items) if item['split'] == 'test']
    from torch.utils.data import Subset
    train_dataset_full = Subset(full_dataset, train_items)
    test_dataset = Subset(full_dataset, test_items)
    val_size = int(VAL_SPLIT * len(train_dataset_full))
    train_size = len(train_dataset_full) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset_full, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # --- Setup Model ---
    model = MVC_SIREN(
        img_channels=1,
        latent_dim=256,
        use_pe=USE_POSITIONAL_ENCODING
    ).to(DEVICE)
    
    l1loss = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)
    
    start_epoch = 0

    # --- Load Checkpoints Logic ---
    model = MVC_SIREN(
        img_channels=1,
        latent_dim=256,
        use_pe=USE_POSITIONAL_ENCODING
    ).to(DEVICE)

    if RESUME_CHECKPOINT and os.path.exists(RESUME_CHECKPOINT):
        print(f"Loading checkpoint: {RESUME_CHECKPOINT}")
        checkpoint = torch.load(RESUME_CHECKPOINT, map_location=DEVICE)

        if IS_STAGE_1: 
            # If we are in Stage 1, we are just resuming a Stage 1 run
            print("Resuming Stage 1 training...")
            model.load_state_dict(checkpoint['model_state'])
            optimizer.load_state_dict(checkpoint['opt_state'])
            start_epoch = checkpoint['epoch'] + 1
        else: 
            # If we are in Stage 2, we must carefully load Stage 1 weights
            print("Initializing Stage 2 from a Stage 1 checkpoint...")
            
            stage1_weights = checkpoint['model_state']
            current_model_dict = model.state_dict()

            # 1. Load all weights from Stage 1 that have a matching name AND shape.
            #    This loads the encoder and all decoder layers except the first one.
            weights_to_load = {
                k: v for k, v in stage1_weights.items() 
                if k in current_model_dict and v.shape == current_model_dict[k].shape
            }
            current_model_dict.update(weights_to_load)
            model.load_state_dict(current_model_dict)
            
            print(f"Loaded {len(weights_to_load)} matching layers. The first decoder layer will be trained from scratch.")
            
            # Start Stage 2 from the epoch number of the loaded checkpoint
            start_epoch = checkpoint['epoch'] + 1
    
    elif IS_STAGE_1 and VOXEL_ENCODER_CHECKPOINT and os.path.exists(VOXEL_ENCODER_CHECKPOINT):
        # This is for starting Stage 1 fresh with the pre-trained voxel encoder
        print(f"Starting Stage 1. Loading encoder weights from: {VOXEL_ENCODER_CHECKPOINT}")
        voxel_checkpoint = torch.load(VOXEL_ENCODER_CHECKPOINT, map_location=DEVICE, weights_only=True)
        encoder_weights = {k: v for k, v in voxel_checkpoint['model_state_dict'].items() if k.startswith('encoder.')}
        model.load_state_dict(encoder_weights, strict=False)
        print("Voxel encoder weights loaded successfully for transfer learning.")


    print("Using device: ", DEVICE)
    print(f"Training Stage: {'1 (Coarse Shape)' if IS_STAGE_1 else '2 (Fine Details)'}")
    print(f"Positional Encoding Enabled: {USE_POSITIONAL_ENCODING}")

    # --- Train Loop ---
    for epoch in range(start_epoch, EPOCHS):
        # --- Learning Rate Warm-up ---
        if epoch < WARMUP_EPOCHS and not RESUME_CHECKPOINT:
            for param_group in optimizer.param_groups:
                param_group['lr'] = LR_WARMUP
        elif epoch == WARMUP_EPOCHS and not RESUME_CHECKPOINT:
            print(f"Warm-up complete. Switching to main learning rate: {LR}")
            for param_group in optimizer.param_groups:
                param_group['lr'] = LR

        model.train()
        t0 = time.time()
        total_train_loss = 0.0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]", leave=False)
        for batch in train_bar:
            pts = batch['points'].to(DEVICE).requires_grad_(True)
            sdfs = batch['sdf'].to(DEVICE).unsqueeze(-1)
            views = batch['views'].to(DEVICE)

            preds = model(views, pts)
            
            loss_sdf = l1loss(preds, sdfs)
            loss_eik = compute_eikonal_loss(preds, pts)
            loss = loss_sdf + LAMBDA_EIK * loss_eik 

            optimizer.zero_grad()
            loss.backward()
            
            # --- Gradient Clipping for Stability ---
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # --- Validation ---
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                pts = batch['points'].to(DEVICE)
                sdfs = batch['sdf'].to(DEVICE).unsqueeze(-1)
                views = batch['views'].to(DEVICE)
                preds = model(views, pts)
                loss_sdf = l1loss(preds, sdfs)
                total_val_loss += loss_sdf.item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        print(f"[Epoch {epoch}] Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | Time: {time.time()-t0:.1f}s")
        scheduler.step(avg_val_loss)
        
        # --- Save Checkpoint with both loss values ---
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'opt_state': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss
        }, os.path.join(OUT_DIR, f"ckpt_epoch_{epoch}.pth"))

if __name__ == "__main__":
    main()