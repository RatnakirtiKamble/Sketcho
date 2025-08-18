# sketch2sdf.py
import torch
import torch.nn as nn
from torchvision import models
import numpy as np

# =========================
# SIREN Layer
# =========================
class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features

        self.linear = nn.Linear(in_features, out_features)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                # Initialization for first layer
                self.linear.weight.uniform_(
                    -1 / self.in_features, 
                    1 / self.in_features
                )
            else:
                # Initialization for deeper layers
                bound = np.sqrt(6 / self.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)
            if self.linear.bias is not None:
                self.linear.bias.zero_()  # Important for stability

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


# =========================
# SIREN Decoder
# =========================
class SIRENDecoder(nn.Module):
    def __init__(self, latent_dim=512, hidden_dim=256, num_layers=4, omega_0=30.0):
        super().__init__()
        self.layers = nn.ModuleList()

        # First layer: concat coords (3) + latent_dim
        self.layers.append(SineLayer(latent_dim + 3, hidden_dim, is_first=True, omega_0=omega_0))
        for _ in range(num_layers - 2):
            self.layers.append(SineLayer(hidden_dim, hidden_dim, omega_0=omega_0))

        # Final linear layer for SDF
        self.final = nn.Linear(hidden_dim, 1)
        with torch.no_grad():
            self.final.weight.uniform_(-np.sqrt(6 / hidden_dim) / omega_0,
                                       np.sqrt(6 / hidden_dim) / omega_0)
            if self.final.bias is not None:
                self.final.bias.zero_()

    def forward(self, latent, coords):
        # latent: (B, latent_dim)
        # coords: (B, N, 3)
        B, N, _ = coords.shape

        latent_expand = latent.unsqueeze(1).expand(-1, N, -1)  # (B, N, latent_dim)
        x = torch.cat([coords, latent_expand], dim=-1)         # (B, N, 3+latent_dim)

        x = x.view(B*N, -1)
        for layer in self.layers:
            x = layer(x)
        x = self.final(x)
        return x.view(B, N, 1)


# =========================
# ResNet-based Sketch Encoder (multi-view)
# =========================
class SketchEncoder(nn.Module):
    def __init__(self, pretrained=True, out_dim=512):
        super().__init__()
        base_model = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)

        # Adapt first conv for 1-channel sketches
        old_conv = base_model.conv1
        base_model.conv1 = nn.Conv2d(
            1, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None
        )
        if pretrained:
            base_model.conv1.weight.data = old_conv.weight.data.mean(dim=1, keepdim=True)

        self.backbone = nn.Sequential(*list(base_model.children())[:-1])  # (B, 512, 1, 1)
        self.fc = nn.Linear(base_model.fc.in_features, out_dim)

    def forward(self, sketches):
        # sketches: (B, V, 1, H, W)
        B, V, C, H, W = sketches.shape
        sketches = sketches.view(B*V, C, H, W)

        feats = self.backbone(sketches)        # (B*V, 512, 1, 1)
        feats = feats.view(B*V, -1)            # (B*V, 512)
        feats = self.fc(feats)                 # (B*V, out_dim)

        feats = feats.view(B, V, -1)           # (B, V, out_dim)

        # Max pool across views
        global_feat, _ = torch.max(feats, dim=1)  # (B, out_dim)
        return global_feat


# =========================
# Full Model
# =========================
class SketchToSDF(nn.Module):
    def __init__(self, latent_dim=512, hidden_dim=256, num_layers=4, omega_0=30.0):
        super().__init__()
        self.encoder = SketchEncoder(pretrained=True, out_dim=latent_dim)
        self.decoder = SIRENDecoder(latent_dim=latent_dim,
                                    hidden_dim=hidden_dim,
                                    num_layers=num_layers,
                                    omega_0=omega_0)

    def forward(self, sketches, coords):
        latent = self.encoder(sketches)    # (B, latent_dim)

        # Return unscaled latent regularization so the training loop controls weighting
        latent_reg = (latent ** 2).mean()
        sdf_pred = self.decoder(latent, coords)
        return sdf_pred, latent_reg



# # -------------------------
# # One training step example
# # -------------------------
# def training_step(model, batch, weights=(1.0, 0.5, 0.1), alpha=20.0):
#     """
#     batch is a dict with:
#       - 'sketches': list of K tensors (B,1,H,W) or tensor (B,K,1,H,W)
#       - 'on_xyz':   (B, Ms, 3) surface points
#       - 'on_norm':  (B, Ms, 3) surface normals (unit)
#       - 'off_xyz':  (B, Mo, 3) off-surface points
#     """
#     sketches = batch['sketches']
#     on_xyz   = batch['on_xyz'].requires_grad_(True)
#     on_norm  = F.normalize(batch['on_norm'], dim=-1)
#     off_xyz  = batch['off_xyz'].requires_grad_(True)

#     # Predict SDF at on- and off-surface points
#     sdf_on,  on_xyz_n, z = model(sketches, on_xyz)
#     sdf_off, off_xyz_n, _ = model(sketches, off_xyz)

#     # Losses
#     w_eik, w_surf, w_off = weights
#     L_eik  = 0.5 * (eikonal_loss(sdf_on, on_xyz_n) + eikonal_loss(sdf_off, off_xyz_n))
#     L_surf = surface_loss(sdf_on, on_xyz_n, on_norm, w_zero=1.0, w_normal=1.0)
#     L_off  = off_surface_loss(sdf_off, alpha=alpha)

#     loss = w_eik * L_eik + w_surf * L_surf + w_off * L_off
#     stats = {
#         'loss': loss.item(),
#         'L_eik': L_eik.item(),
#         'L_surf': L_surf.item(),
#         'L_off': L_off.item()
#     }
#     return loss, stats
