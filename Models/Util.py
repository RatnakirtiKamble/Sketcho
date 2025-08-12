import torch
import numpy as np

def compute_eikonal_loss(pred, coords):
    # pred: (B,N,1) ; coords: (B,N,3)
    grads = torch.autograd.grad(
        outputs=pred,
        inputs=coords,
        grad_outputs=torch.ones_like(pred),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    grad_norm = torch.norm(grads + 1e-6, dim=-1)
    return ((grad_norm - 1.0) ** 2).mean()

def save_mesh_from_sdf(query_coords, sdf_vals, res, out_path, center, scale):
    # query_coords: (res^3,3) grid coords, sdf_vals: (res^3,) numpy
    # This function reconstructs mesh via marching cubes. Requires skimage.
    import numpy as np
    from skimage import measure
    sdf_grid = sdf_vals.reshape((res, res, res))
    verts, faces, normals, _ = measure.marching_cubes(sdf_grid, level=0.0)
    # transform verts back to world coords; assume query_coords grid spans [min,max] equal spacing
    # We'll assume center, scale mapping: world = verts_norm * scale + center
    verts = verts.astype(np.float32)
    verts = verts * (2.0*scale/(res-1)) + (center - scale)
    # save as simple OBJ
    with open(out_path, 'w') as f:
        for v in verts:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for face in faces + 1:
            f.write(f"f {face[0]} {face[1]} {face[2]}\n")