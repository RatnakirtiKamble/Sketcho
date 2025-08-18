import torch
import numpy as np
import torch.nn.functional as F


# -------------------------
# Utilities: grads & Laplace
# -------------------------
def gradient(y, x):
    # y: (B, M, 1), x: (B, M, 3)
    grad = torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y),
        create_graph=True, retain_graph=True, only_inputs=True
    )[0]
    return grad


# -------------------------
# SDF losses (SIREN §4.2)
# -------------------------
def eikonal_loss(sdf, xyz):
    # sdf: (B,M,1) ; xyz: (B,M,3) with requires_grad=True
    grads = gradient(sdf, xyz)                 # (B,M,3)
    return ((grads.norm(dim=-1) - 1.0) ** 2).mean()

def surface_loss(sdf_on, xyz_on, normals_on, w_zero=1.0, w_normal=1.0):
    # Enforce Φ(x)=0 and ∇Φ(x) aligned with n(x) on the surface
    grads_on = gradient(sdf_on, xyz_on)        # (B,Ms,3)
    zero_term = (sdf_on.abs()).mean()
    normal_term = (1.0 - (F.cosine_similarity(grads_on, normals_on, dim=-1))).mean()
    return w_zero * zero_term + w_normal * normal_term

def off_surface_loss(sdf_off, alpha=20.0):
    # ψ(Φ) = exp(-α |Φ|)
    return torch.exp(-alpha * sdf_off.abs()).mean()

def silhouette_loss(model, sketches, device, grid_res=64):
    """
    Ensure SDF zero-level set projects to sketch silhouettes
    """
    B = sketches.shape[0]
    
    # Sample points near surface (more efficient than full grid)
    n_samples = 8192
    coords = torch.rand(B, n_samples, 3, device=device) * 2 - 1  # [-1,1]³
    
    with torch.no_grad():
        sdf_pred, _ = model(sketches, coords)  # Ignore latent_reg
    
    # Find points close to surface (|SDF| < threshold)
    surface_mask = (sdf_pred.abs() < 0.05).squeeze(-1)  # (B, n_samples)
    
    loss = 0.0
    for b in range(B):
        if surface_mask[b].sum() == 0:
            continue
            
        surface_points = coords[b][surface_mask[b]]  # (N_surf, 3)
        
        # Project to 3 orthographic views
        # Front view (X-Y plane, looking along Z)
        front_proj = surface_points[:, :2]  # (N_surf, 2)
        
        # Side view (Z-Y plane, looking along X) 
        side_proj = surface_points[:, [2, 1]]  # (N_surf, 2)
        
        # Top view (X-Z plane, looking along Y)
        top_proj = surface_points[:, [0, 2]]  # (N_surf, 2)
        
        projections = [front_proj, side_proj, top_proj]
        
        # Compare with sketch silhouettes
        for view_idx, proj in enumerate(projections):
            if len(proj) == 0:
                continue
                
            # Convert projections to image coordinates
            proj_img = ((proj + 1) * 0.5 * (grid_res - 1)).long()
            proj_img = torch.clamp(proj_img, 0, grid_res - 1)
            
            # Create binary occupancy map
            occupancy = torch.zeros(grid_res, grid_res, device=device)
            if len(proj_img) > 0:
                occupancy[proj_img[:, 1], proj_img[:, 0]] = 1.0
            
            # Resize sketch to match
            sketch_view = sketches[b, view_idx, 0]  # (H, W)
            sketch_resized = F.interpolate(
                sketch_view.unsqueeze(0).unsqueeze(0), 
                size=(grid_res, grid_res), 
                mode='bilinear'
            ).squeeze()
            
            # Convert sketch to binary (assuming white background)
            sketch_binary = (sketch_resized < 0).float()  # Assuming normalized [-1,1]
            
            # Compare silhouettes using IoU-like loss
            intersection = (occupancy * sketch_binary).sum()
            union = occupancy.sum() + sketch_binary.sum() - intersection
            
            if union > 0:
                iou = intersection / union
                loss += (1.0 - iou)
    
    return loss / B


def silhouette_loss_soft(
    model,
    sketches,
    device,
    n_samples=1024,
    beta=2.0,
    tau=0.03,
    tau_support=0.1,
    align_corners=False,
):
    """
    Differentiable silhouette consistency.
    - Sample 3D points in [-1,1]^3
    - Compute soft surface occupancy via logits = beta * (tau - |SDF|)
    - Project points to 3 orthographic views and sample sketch masks with grid_sample
    - Use BCE-with-logits between occupancy logits and target sketch occupancy

    Returns a scalar loss with gradients flowing through the model.
    """
    B = sketches.shape[0]

    # Sample points in the volume
    coords = torch.rand(B, n_samples, 3, device=device) * 2 - 1

    # Predict SDF at sampled points (keep grads)
    sdf_pred, _ = model(sketches, coords)  # (B, N, 1)
    
    # Correct logits: positive when close to surface (|SDF| < tau), negative when far
    # This encourages occupancy near the surface
    logits = beta * (tau - sdf_pred.abs().squeeze(-1))  # (B, N)

    def sample_view(view_index: int):
        # sketches: (B, V, 1, H, W) -> (B,1,H,W)
        img = sketches[:, view_index, 0, :, :].unsqueeze(1)

        x = coords[:, :, 0]
        y = coords[:, :, 1]
        z = coords[:, :, 2]

        # Build grid for sampling: (B, H_out=1, W_out=N, 2)
        # Standard orthographic projections - adjust these if your sketches use different conventions
        if view_index == 0:  # front: (x, y) - looking along +Z
            u = x
            v = y  # Try without negative sign first
        elif view_index == 1:  # top: (x, z) - looking along +Y
            u = x
            v = z  # Try without negative sign first
        else:  # side: (z, y) - looking along +X
            u = z
            v = y  # Try without negative sign first

        grid = torch.stack([u, v], dim=-1).unsqueeze(1)
        # Sample normalized sketch; input is in [-1,1] due to dataset normalization
        sampled = F.grid_sample(
            img, grid, mode='bilinear', padding_mode='zeros', align_corners=align_corners
        ).squeeze(2).squeeze(1)  # (B, N)

        # Map [-1,1] -> [0,1], where 1 = stroke (foreground)
        # Assuming sketches are normalized to [-1,1] with strokes being negative (darker)
        target_occupancy = torch.clamp((1.0 - sampled) * 0.5, 0.0, 1.0)
        return target_occupancy

    targets = [sample_view(0), sample_view(1), sample_view(2)]
    target_mean = (targets[0] + targets[1] + targets[2]) / 3.0  # (B, N) in [0,1]

    # Focus on near-surface points using a detached support mask to avoid trivial collapse
    abs_sdf = sdf_pred.abs().squeeze(-1)
    support = (tau_support - abs_sdf).clamp(min=0.0).detach()  # (B, N)

    # Class balancing for sparse strokes
    eps = 1e-6
    pos_frac = (target_mean * (support > 0).float()).sum() / ((support > 0).float().sum() + eps)
    pos_weight_val = ((1.0 - pos_frac + eps) / (pos_frac + eps)).clamp(0.5, 10.0)
    bce = torch.nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight_val)
    loss_map = bce(logits, target_mean)  # (B, N)

    weighted = loss_map * (support + eps)
    denom = support.sum() + eps
    loss = weighted.sum() / denom

    # Diagnostics for logging
    with torch.no_grad():
        support_ratio = (support > 0).float().mean()
        target_mean_val = target_mean.mean()
        metrics = {
            'support_ratio': support_ratio.detach(),
            'target_mean': target_mean_val.detach(),
            'pos_frac': pos_frac.detach(),
        }

    return loss, metrics

# -------------------------
# Mesh extraction (marching cubes)
# -------------------------
@torch.no_grad()
def extract_mesh(model, sketches, N=256, max_batch=64**3, device='cuda'):
    """
    Evaluate SDF on a dense grid in [-1,1]^3 and run marching cubes.
    Returns (verts, faces) as numpy arrays.
    """
    from skimage.measure import marching_cubes
    B = sketches[0].shape[0] if isinstance(sketches, (list,tuple)) else sketches.shape[0]
    assert B == 1, "Use batch size 1 for mesh extraction or loop over batch."

    model.eval()
    # Get latent from sketches
    z = model.encoder(sketches)  # (1, D)

    # Prepare grid
    voxel_origin = torch.tensor([-1.0, -1.0, -1.0], device=device)
    voxel_size = 2.0 / (N - 1)
    idx = torch.arange(N, device=device)
    X, Y, Z = torch.meshgrid(idx, idx, idx, indexing='ij')
    xyz = torch.stack([X, Y, Z], dim=-1).view(-1, 3).float()
    xyz = voxel_origin + xyz * voxel_size  # map to [-1,1]
    num = xyz.shape[0]

    sdf_vals = torch.zeros(num, 1, device=device)
    head = 0
    while head < num:
        tail = min(head + max_batch, num)
        coords = xyz[head:tail].unsqueeze(0)  # (1, m, 3)
        sdf_chunk = model.decoder(coords, z).squeeze(0)  # (m,1)
        sdf_vals[head:tail] = sdf_chunk
        head = tail

    sdf_grid = sdf_vals.view(N, N, N).detach().cpu().numpy()
    verts, faces, normals, _ = marching_cubes(sdf_grid, level=0.0, spacing=(voxel_size, voxel_size, voxel_size))
    # Shift back to world coords
    verts = verts + np.array(voxel_origin.cpu().numpy())
    return verts, faces.astype(np.int32)


@torch.no_grad()
def silhouette_debug_images(
    model,
    sketches,
    device,
    n_samples=2048,
    grid_res=128,
    tau_support=0.1,
    align_corners=False,
):
    """
    Produce RGB overlays showing sketch (red) vs predicted near-surface occupancy (green)
    for three orthographic views. Intended for TensorBoard visualization.
    Returns dict { 'front': CxHxW, 'top': CxHxW, 'side': CxHxW } with C=3 and values in [0,1].
    """
    model.eval()
    B = sketches.shape[0]
    assert B >= 1, "Need at least one sample to visualize"

    coords = torch.rand(B, n_samples, 3, device=device) * 2 - 1
    sdf_pred, _ = model(sketches.to(device), coords)
    near = (sdf_pred.abs().squeeze(-1) < tau_support)  # (B, N)

    def proj_to_grid(u, v):
        px = ((u + 1) * 0.5 * (grid_res - 1)).long().clamp(0, grid_res - 1)
        py = ((v + 1) * 0.5 * (grid_res - 1)).long().clamp(0, grid_res - 1)
        return px, py

    def build_overlay(view_index: int):
        b = 0
        mask = near[b]
        pts = coords[b][mask]
        if pts.numel() == 0:
            occ = torch.zeros(grid_res, grid_res, device=device)
        else:
            x = pts[:, 0]
            y = pts[:, 1]
            z = pts[:, 2]
            if view_index == 0:  # front: (x, y)
                u, v = x, -y
            elif view_index == 1:  # top: (x, z)
                u, v = x, -z
            else:  # side: (z, y)
                u, v = z, -y
            px, py = proj_to_grid(u, v)
            occ = torch.zeros(grid_res * grid_res, device=device)
            flat_idx = py * grid_res + px
            occ.scatter_(0, flat_idx, 1.0)
            occ = occ.view(grid_res, grid_res)

        # Prepare sketch view resized to grid_res
        sketch_view = sketches[b, view_index, 0].unsqueeze(0).unsqueeze(0).to(device)
        sketch_resized = F.interpolate(
            sketch_view, size=(grid_res, grid_res), mode='bilinear', align_corners=align_corners
        ).squeeze()
        sketch_fg = torch.clamp((1.0 - sketch_resized) * 0.5, 0.0, 1.0)

        # Build RGB overlay: R=sketch, G=pred occupancy
        rgb = torch.stack([sketch_fg, occ, torch.zeros_like(occ)], dim=0)
        return rgb

    images = {
        'front': build_overlay(0).detach().cpu(),
        'top': build_overlay(1).detach().cpu(),
        'side': build_overlay(2).detach().cpu(),
    }
    return images
