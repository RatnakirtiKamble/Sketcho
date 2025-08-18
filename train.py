import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F

# Make sure to use the correct paths to your custom modules
from Models.Dataset import SketchSDFDataset
from Models.Model import SketchToSDF
from Models.Util import eikonal_loss, surface_loss, off_surface_loss, silhouette_loss_soft, silhouette_debug_images

# -----------------------------
# Config
# -----------------------------
CSV_FILE = "./Annotations/sketchToSDF.csv"
BATCH_SIZE = 4
NUM_EPOCHS = 100
LEARNING_RATE = 5e-5
LATENT_DIM = 512
ALPHA_OFF = 20.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VAL_SPLIT = 0.1
TB_LOGDIR = "runs/siren_training_final"

# -----------------------------
# Progressive Training Strategy
# -----------------------------
def get_dynamic_weights(epoch, total_epochs):
    progress = epoch / total_epochs
    # Keep geometry losses reasonably strong but not exploding
    data_weight = max(0.5 * (1 - progress), 0.1)
    geom_weight = min(1.0 + 0.5 * progress, 1.5)
    
    if epoch < 5: sil_weight = 0.0
    elif epoch < 30: sil_weight = ((epoch - 5) / 25.0) * 0.2
    else: sil_weight = 0.3
    
    return {
        'eikonal': geom_weight,
        'surface': geom_weight * 5.0,
        'off_surface': geom_weight,
        'data_fit': data_weight,
        'silhouette': sil_weight,
        'latent_reg': 1e-4,
    }

# -----------------------------
# Loss Computation Function
# -----------------------------
def compute_losses(batch, model, weights, training=True):
    sketches = batch['sketches'].to(DEVICE)
    on_xyz = batch['on_xyz'].to(DEVICE).float()
    off_xyz = batch['off_xyz'].to(DEVICE).float()
    on_norm = batch['on_norm'].to(DEVICE).float()
    has_normals = batch.get('has_normals', torch.tensor(True)).to(DEVICE)
    sdf_on = batch['sdf_on'].to(DEVICE).float()
    sdf_off = batch['sdf_off'].to(DEVICE).float()

    if training:
        on_xyz.requires_grad_(True)
        off_xyz.requires_grad_(True)

    sdf_on_pred, latent_reg_on = model(sketches, on_xyz)
    sdf_off_pred, latent_reg_off = model(sketches, off_xyz)
    
    # Model returns unscaled latent regularization; apply weight outside
    L_latent_reg = (latent_reg_on + latent_reg_off) * 0.5
    L_data = F.mse_loss(sdf_on_pred, sdf_on) + 0.1 * F.mse_loss(sdf_off_pred, sdf_off)
    
    if training:
        L_eik = (eikonal_loss(sdf_on_pred, on_xyz) + eikonal_loss(sdf_off_pred, off_xyz)) * 0.5
        if has_normals is True or (isinstance(has_normals, torch.Tensor) and has_normals.all()):
            L_surf = surface_loss(sdf_on_pred, on_xyz, on_norm)
        else:
            # Fall back to zero-term only when normals are missing
            L_surf = (sdf_on_pred.abs()).mean()
        L_off = off_surface_loss(sdf_off_pred, alpha=ALPHA_OFF)
        # Differentiable silhouette term with diagnostics and gating when support is too low
        effective_sil_w = 0.0  # default
        if weights['silhouette'] > 0:
            L_silhouette_val, sil_metrics = silhouette_loss_soft(model, sketches, DEVICE)
            # Gate: if support too low, downweight silhouette to avoid noisy grads
            effective_sil_w = float(weights['silhouette'])
            if sil_metrics['support_ratio'] < 0.02:
                effective_sil_w = 0.0
            elif sil_metrics['support_ratio'] < 0.05:
                effective_sil_w *= 0.25
            elif sil_metrics['support_ratio'] < 0.1:
                effective_sil_w *= 0.5
        else:
            L_silhouette_val = torch.tensor(0.0, device=DEVICE)
            sil_metrics = {'support_ratio': torch.tensor(0.0, device=DEVICE), 'target_mean': torch.tensor(0.0, device=DEVICE), 'pos_frac': torch.tensor(0.0, device=DEVICE)}
    else:
        L_eik, L_surf, L_off = 0.0, 0.0, 0.0
        L_silhouette_val = torch.tensor(0.0, device=DEVICE)
        effective_sil_w = 0.0

    total_loss = (
        weights['eikonal'] * L_eik
        + weights['surface'] * L_surf
        + weights['off_surface'] * L_off
        + weights['data_fit'] * L_data
        + weights['latent_reg'] * L_latent_reg
        + (effective_sil_w if training else 0.0) * L_silhouette_val
    )

    out = {
        'total': total_loss,
        'eikonal': L_eik,
        'surface': L_surf,
        'off_surface': L_off,
        'data_fit': L_data,
        'silhouette': L_silhouette_val,
        'latent_reg': L_latent_reg,
    }
    # Attach diagnostics for logging in training loop
    if training:
        out['sil_support_ratio'] = sil_metrics['support_ratio']
        out['sil_target_mean'] = sil_metrics['target_mean']
        out['sil_pos_frac'] = sil_metrics['pos_frac']
        out['sil_weight_effective'] = torch.tensor(effective_sil_w, device=DEVICE)
    return out

# -----------------------------
# Main Execution Block
# -----------------------------
def main():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs(TB_LOGDIR, exist_ok=True)
    writer = SummaryWriter(log_dir=TB_LOGDIR)
    
    print(f"Using device: {DEVICE}")

    # --- Dataset & Dataloader ---
    full_dataset = SketchSDFDataset(CSV_FILE)
    val_size = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    def collate_skip_none(batch):
        batch = [b for b in batch if b is not None]
        if not batch: return None
        return torch.utils.data._utils.collate.default_collate(batch)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, collate_fn=collate_skip_none)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, collate_fn=collate_skip_none)

    # --- Model & Optimizer ---
    model = SketchToSDF(latent_dim=LATENT_DIM).to(DEVICE)
    # Freeze encoder for warmup
    for p in model.encoder.parameters():
        p.requires_grad = False
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

    global_step = 0
    best_val_loss = float('inf')

    # --- Training Loop ---
    for epoch in range(NUM_EPOCHS):
        current_weights = get_dynamic_weights(epoch, NUM_EPOCHS)
        # Unfreeze encoder after warmup
        if epoch == 5:
            for p in model.encoder.parameters():
                p.requires_grad = True
            optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        # Reduce silhouette weight if batch size is small to prevent noisy grads
        if BATCH_SIZE < 4:
            current_weights['silhouette'] *= 0.5
        
        model.train()
        train_losses = {'total': 0, 'eikonal': 0, 'surface': 0, 'off_surface': 0, 'data_fit': 0, 'silhouette': 0, 'latent_reg': 0}

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]")
        for batch in pbar:
            if batch is None: continue
            optimizer.zero_grad()
            losses = compute_losses(batch, model, current_weights, training=True)
            losses['total'].backward()
            # Log gradient norms to help diagnose instability
            total_grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_grad_norm += p.grad.data.norm(2).item()
            writer.add_scalar('Train_Step/grad_norm_total', total_grad_norm, global_step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            for key in train_losses:
                train_losses[key] += losses[key] if isinstance(losses[key], (int, float)) else losses[key].item()
            for key, value in losses.items():
                val = value if isinstance(value, (int, float)) else value.item()
                writer.add_scalar(f'Train_Step/{key}', val, global_step)
            # Log silhouette diagnostics if present
            if 'sil_support_ratio' in losses:
                writer.add_scalar('Train_Step/sil_support_ratio', losses['sil_support_ratio'].item(), global_step)
                writer.add_scalar('Train_Step/sil_target_mean', losses['sil_target_mean'].item(), global_step)
                writer.add_scalar('Train_Step/sil_pos_frac', losses['sil_pos_frac'].item(), global_step)
                writer.add_scalar('Train_Step/sil_weight_effective', losses['sil_weight_effective'].item(), global_step)
                # Periodic visualization
                if global_step % 1000 == 0 and losses['sil_weight_effective'].item() > 0.0:
                    try:
                        imgs = silhouette_debug_images(model, batch['sketches'][:1].detach().cpu(), DEVICE)
                        writer.add_image('Silhouette/front', imgs['front'], global_step)
                        writer.add_image('Silhouette/top', imgs['top'], global_step)
                        writer.add_image('Silhouette/side', imgs['side'], global_step)
                    except Exception:
                        pass
            pbar.set_postfix({k: f"{v:.4f}" for k, v in losses.items() if k != 'total' and isinstance(v, (int, float, torch.Tensor))})
            global_step += 1

        for key in train_losses: train_losses[key] /= len(train_loader)
        
        # --- Validation ---
        model.eval()
        val_losses = {'total': 0, 'eikonal': 0, 'surface': 0, 'off_surface': 0, 'data_fit': 0, 'silhouette': 0, 'latent_reg': 0}
        with torch.no_grad():
            for batch in val_loader:
                if batch is None: continue
                losses = compute_losses(batch, model, current_weights, training=False)
                for key in val_losses:
                    val_losses[key] += losses[key] if isinstance(losses[key], (int, float)) else losses[key].item()
        
        for key in val_losses: val_losses[key] /= len(val_loader)
        
        # --- CORRECTED TENSORBOARD LOGGING FOR VALIDATION ---
        for key, value in val_losses.items(): 
            writer.add_scalar(f'Val_Epoch/{key}', value, epoch)
        
        print(f"Epoch {epoch+1}: Train={train_losses['total']:.4f}, Val={val_losses['total']:.4f}")

        # --- Save Checkpoints ---
        # Save best
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            torch.save(
                {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': best_val_loss,
                },
                os.path.join("checkpoints", "best_model.pth"),
            )
        # Save every epoch
        torch.save(
            {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_losses['total'],
            },
            os.path.join("checkpoints", f"epoch_{epoch+1:03d}.pth"),
        )
            
    print("✅ Training finished!")
    writer.close()

if __name__ == '__main__':
    main()