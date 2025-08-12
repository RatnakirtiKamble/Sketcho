import math
import torch
import torch.nn as nn
import torchvision

# -------------------- Positional Encoder --------------------
class PositionalEncoder(nn.Module):
    """Encodes 3D coordinates into a higher-dimensional space."""
    def __init__(self, in_dim=3, num_freqs=6, include_input=True):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        self.freq_bands = 2.0 ** torch.arange(num_freqs)
        
        self.output_dim = 0
        if include_input:
            self.output_dim += in_dim
        self.output_dim += self.num_freqs * in_dim * 2

    def forward(self, coords):
        """
        Args:
            coords (torch.Tensor): Coordinates of shape (B, N, 3)
        Returns:
            torch.Tensor: Encoded coordinates of shape (B, N, output_dim)
        """
        outputs = []
        if self.include_input:
            outputs.append(coords)
        
        # Reshape for broadcasting
        points_expanded = coords.unsqueeze(-2)
        freqs = self.freq_bands.to(coords.device).view(1, 1, -1, 1)
        
        # Apply sin and cos functions
        scaled_points = points_expanded * freqs
        sines = torch.sin(scaled_points)
        cosines = torch.cos(scaled_points)
        
        # Flatten and append
        outputs.append(sines.flatten(start_dim=-2))
        outputs.append(cosines.flatten(start_dim=-2))
        
        return torch.cat(outputs, dim=-1)

# -------------------- SIREN Decoder (Unchanged) --------------------
class Sine(nn.Module):
    def __init__(self, w0=30.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)

def init_siren_layer(layer, is_first=False, w0=30.0):
    with torch.no_grad():
        in_dim = layer.weight.size(1)
        if is_first:
            bound = 1 / in_dim
        else:
            bound = math.sqrt(6 / in_dim) / w0
        layer.weight.uniform_(-bound, bound)

class SirenDecoder(nn.Module):
    def __init__(self, in_dim=3, latent_dim=128, hidden=256, hidden_layers=5, w0=30.0):
        super().__init__()
        self.w0 = w0
        self.latent_dim = latent_dim
        net_in = in_dim + latent_dim
        layers = []
        layers.append(nn.Linear(net_in, hidden))
        layers.append(Sine(w0=w0))
        for i in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(Sine(w0=w0))
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

        init_siren_layer(self.net[0], is_first=True, w0=w0)
        for m in self.net[1:]:
            if isinstance(m, nn.Linear):
                init_siren_layer(m, is_first=False, w0=w0)

    def forward(self, coords, latent):
        B, N, _ = coords.shape
        latent_exp = latent.unsqueeze(1).expand(-1, N, -1)
        inp = torch.cat([coords, latent_exp], dim=-1)
        out = self.net(inp.view(B*N, -1))
        return out.view(B, N, 1)

# -------------------- MVCNN Encoder (Unchanged) --------------------
class MVCNNEncoder(nn.Module):
    def __init__(self, in_channels=1, base_model='resnet34', feature_dim=256, pretrained=True):
        super().__init__()
        if base_model == 'resnet34':
            weights = torchvision.models.ResNet34_Weights.DEFAULT if pretrained else None
            self.backbone = torchvision.models.resnet34(weights=weights)
        elif base_model == 'resnet18':
            weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = torchvision.models.resnet18(weights=weights)
        else:
            raise NotImplementedError(f"Base model '{base_model}' not implemented.")
        
        feat_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.fc = nn.Linear(feat_dim, feature_dim)
        self.feature_dim = feature_dim

        if in_channels != 3:
            conv1 = self.backbone.conv1
            new_conv1 = nn.Conv2d(in_channels, conv1.out_channels,
                                  kernel_size=conv1.kernel_size, stride=conv1.stride,
                                  padding=conv1.padding, bias=conv1.bias is not None)
            with torch.no_grad():
                if conv1.weight.shape[1] == 3:
                    new_conv1.weight[:] = conv1.weight.mean(dim=1, keepdim=True)
            self.backbone.conv1 = new_conv1

    def forward(self, views):
        B, V, C, H, W = views.shape
        x = views.view(B*V, C, H, W)
        feat = self.backbone(x)
        feat = self.fc(feat)
        feat = feat.view(B, V, self.feature_dim)
        pooled = feat.mean(dim=1)
        return pooled

# -------------------- Combined Model (MODIFIED FOR CURRICULUM) --------------------
class MVC_SIREN(nn.Module):
    def __init__(self, img_channels=1, latent_dim=256, siren_hidden=256, num_freqs=6, use_pe=True):
        super().__init__()
        self.use_pe = use_pe
        self.encoder = MVCNNEncoder(in_channels=img_channels, feature_dim=latent_dim, base_model='resnet34', pretrained=True)
        
        self.positional_encoder = PositionalEncoder(in_dim=3, num_freqs=num_freqs)
        
        # The input dimension for the decoder now depends on whether we use PE
        if self.use_pe:
            decoder_in_dim = self.positional_encoder.output_dim
        else:
            decoder_in_dim = 3 # Just raw (x,y,z) coordinates
            
        # Made the decoder deeper to increase its capacity
        self.decoder = SirenDecoder(in_dim=decoder_in_dim, latent_dim=latent_dim, hidden=siren_hidden, hidden_layers=8)

    def forward(self, views, query_points):
        # views: (B, V, C, H, W), query_points: (B, N, 3)
        z = self.encoder(views)
        
        # Conditionally apply positional encoding based on the flag
        if self.use_pe:
            coords_encoded = self.positional_encoder(query_points)
        else:
            coords_encoded = query_points
            
        sdf = self.decoder(coords_encoded, z)
        return sdf