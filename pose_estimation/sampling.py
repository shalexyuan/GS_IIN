import numpy as np
import torch
import math
import open3d as o3d
from pose_estimation.quadricell import (
    compute_quadricell_centers,
    mask_and_compute_rays,
    mask_degraded_ellipsoids,
)
from pose_estimation.sym_eig_3x3 import sym_eig_3x3
from scene import GaussianModel
from utils.sh_utils import eval_sh


def sampling_sphere(
    dtype: torch.dtype = torch.float32, device: torch.device = "cpu", num_viewdirs=5000
):
    sampling = torch.rand(num_viewdirs, 2, dtype=dtype, device=device)
    theta = 2 * math.pi * sampling[..., 0]
    phi = torch.arccos(1 - 2 * sampling[..., 1])
    x = torch.sin(phi) * torch.cos(theta)
    y = torch.sin(phi) * torch.sin(theta)
    z = torch.cos(phi)

    return torch.stack((x, y, z), dim=-1)


def batch_cov(points):
    B, N, D = points.size()
    mean = points.mean(dim=1).unsqueeze(1)
    diffs = (points - mean).reshape(B * N, D)
    prods = torch.bmm(diffs.unsqueeze(2), diffs.unsqueeze(1)).reshape(B, N, D, D)
    bcov = prods.sum(dim=1) / (N - 1)  # Unbiased estimate
    return bcov  # (B, D, D)


def disambiguate_vector_directions(
    df: torch.Tensor, vecs: torch.Tensor
) -> torch.Tensor:
    """
    Disambiguates normal directions according to [1].

    References:
      [1] Tombari, Salti, Di Stefano: Unique Signatures of Histograms for
      Local Surface Description, ECCV 2010.
    """
    # parse out K from the shape of knns
    K = df.shape[-2]

    # the difference between the mean of each neighborhood and
    # each element of the neighborhood
    # projection of the difference on the principal direction
    proj = (vecs[..., None, :] * df).sum(-1)
    # check how many projections are positive
    n_pos = torch.sum((proj > 0).to(dtype=df.dtype), dim=2, keepdim=True)
    # flip the principal directions where number of positive correlations
    flip = (n_pos < (0.5 * K)).to(dtype=df.dtype)
    vecs = (1.0 - 2.0 * flip) * vecs
    return vecs


def compute_normals(point_cloud_chunk, point_cloud, k_neighbors=20):
    """
    Compute normals for each point in a point cloud using PyTorch.

    Args:
        point_cloud_chunk (torch.Tensor): Input point cloud with shape (N, 3), where N is the number of points to generate the normal with.
        point_cloud (torch.Tensor): Input point cloud with shape (N, 3), where N is the number of points.
        k_neighbors (int): Number of nearest neighbors to consider for normal estimation.

    Returns:
        torch.Tensor: Normals for each point in the point cloud with shape (N, 3).
    """
    # Compute the pairwise distances between points
    point_cloud_chunk = point_cloud_chunk.unsqueeze(0)  # Add a batch dimension
    point_cloud = point_cloud.unsqueeze(0)  # Add a batch dimension
    pairwise_distances = torch.cdist(point_cloud_chunk, point_cloud, p=2.0)

    # Find the k-nearest neighbors for each point
    _, indices = torch.topk(pairwise_distances, k_neighbors, dim=2, largest=False)

    # Extract the coordinates of the k-nearest neighbors
    neighbour_points = torch.gather(
        point_cloud[:, None].expand(-1, point_cloud_chunk.shape[1], -1, -1),
        dim=2,
        index=indices[:, :, :, None].expand(-1, -1, -1, 3),
    )

    # Compute the covariance matrix for each point
    neighbor_points_mean = torch.mean(neighbour_points, dim=-2, keepdim=True)
    neighbor_points_centered = neighbour_points - neighbor_points_mean
    # covariance_matrix = torch.cov(neighbor_points_centered, dim=-1)
    covariance_matrix = neighbor_points_centered.mT @ neighbor_points_centered

    _, local_coord_frames = sym_eig_3x3(covariance_matrix, eigenvectors=True)
    # disambiguate the directions of individual principal vectors
    # disambiguate normal
    n = disambiguate_vector_directions(
        neighbor_points_centered, local_coord_frames[:, :, :, 0]
    )
    # disambiguate the main curvature
    z = disambiguate_vector_directions(
        neighbor_points_centered, local_coord_frames[:, :, :, 2]
    )
    # the secondary curvature is just a cross between n and z
    y = torch.torch.linalg.cross(n, z, dim=-1)
    # cat to form the set of principal directions
    local_coord_frames = torch.stack((n, y, z), dim=3)

    # The normal vector is the eigenvector corresponding to the smallest eigenvalue
    return local_coord_frames[0, :, :, 0] / torch.linalg.norm(
        local_coord_frames[0, :, :, 0], dim=-1, keepdim=True
    )


def evaluate_viewdirs_color(
    shs_view: torch.Tensor,
    viewdir: torch.Tensor,  # [n, 3]
    active_sh_degree: int,
):
    sh2rgb = eval_sh(active_sh_degree, shs_view, -viewdir)
    colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)

    return colors_precomp.view(*viewdir.shape)


@torch.no_grad()
def generate_all_possible_rays(
    model: GaussianModel,
    bbox_max=None,
    bbox_min=None,
    num_viewdirs_per_chunk=10240,
    sample_quadricell_targets=50,
    dino_features=None
):
    all_points = model.get_xyz

    # get ellipsoid subsample
    scale_all = model.get_scaling
    mask_valid = mask_degraded_ellipsoids(
        scale_all[..., 0],
        scale_all[..., 1],
        scale_all[..., 2],
    )

    if bbox_max is not None and bbox_min is not None:
        # Create a mask for points inside the bounding box
        # Points with coordinates between bbox_min and bbox_max are considered inside
        mask_inside_bbox = torch.ones_like(all_points[:, 0], dtype=torch.bool)
        
        # Check each dimension (x, y, z)
        for dim in range(3):
            # Points must be greater than or equal to bbox_min
            mask_inside_bbox = mask_inside_bbox & (all_points[:, dim] >= bbox_min[dim])
            # Points must be less than or equal to bbox_max
            mask_inside_bbox = mask_inside_bbox & (all_points[:, dim] <= bbox_max[dim])

        mask_valid = mask_valid & mask_inside_bbox

    valid_num_elements = torch.count_nonzero(mask_valid).item()
    point_ellipsoid_idx = torch.randperm(
        valid_num_elements, dtype=torch.long, device=all_points.device
    )[: min(1000, valid_num_elements)]
    point_sampling = all_points[mask_valid][point_ellipsoid_idx]

    pts_per_chunk = 2500
    chunks = torch.split(
        torch.arange(
            0,
            point_sampling.shape[0],
            device=point_sampling.device,
            dtype=torch.long,
        ),
        pts_per_chunk,
    )
    computed_normals = []
    for chunk in chunks:
        computed_normals.append(
            compute_normals(point_sampling[chunk], point_sampling, k_neighbors=20)
        )
    point_normals = torch.cat(computed_normals, dim=0)

    scale = model.get_scaling[mask_valid][point_ellipsoid_idx]
    points, ellipsoid_id = compute_quadricell_centers(
        scale[..., 0],
        scale[..., 1],
        scale[..., 2],
        target_points=sample_quadricell_targets,
    )

    sampling_cov = model.get_covariance_mat()[mask_valid][point_ellipsoid_idx]
    sampling_rot = model.get_rotation_mat()[mask_valid][point_ellipsoid_idx]
    (
        point_sampling_broadcast,
        rotated_directions,
        point_ellipsoid_idx_broadcast,
    ) = mask_and_compute_rays(
        points,
        ellipsoid_id,
        point_normals,
        point_sampling,
        sampling_cov,
        sampling_rot,
        direction_mode="isocell",
    )

    # the function is the same but its real use is to display the selected viewdirs
    point_sampling_broadcast = point_sampling_broadcast.reshape(
        -1, point_sampling_broadcast.shape[-1]
    )
    point_ellipsoid_idx_broadcast = point_ellipsoid_idx_broadcast.reshape(-1)
    original_id_ellipsoid_idx = torch.arange(
        0,
        all_points.shape[0],
        dtype=torch.long,
        device=point_ellipsoid_idx_broadcast.device,
    )[mask_valid][point_ellipsoid_idx][point_ellipsoid_idx_broadcast]
    rays_dir = rotated_directions.reshape(-1, rotated_directions.shape[-1])

    pts_per_chunk = num_viewdirs_per_chunk
    chunks = torch.split(
        torch.arange(
            0,
            point_sampling_broadcast.shape[0],
            device=point_sampling.device,
            dtype=torch.long,
        ),
        pts_per_chunk,
    )

    shs_view = model.get_features.transpose(1, 2).view(
        -1, 3, (model.max_sh_degree + 1) ** 2
    )[original_id_ellipsoid_idx]

    rgbs = []
    dinos = []

    for chunk in chunks:
        chunk_sh_view = shs_view[chunk]
        line_direction = rays_dir[chunk]

        rgb = evaluate_viewdirs_color(
            chunk_sh_view, line_direction, model.active_sh_degree
        )
        rgbs.append(rgb)

        if dino_features is not None:
            chunk_dino_features = dino_features[chunk]
            dinos.append(chunk_dino_features)

    rgbs = torch.cat(rgbs, dim=0)
    
    if len(dinos) > 0:
        dinos = torch.cat(dinos, dim=0)
    else:
        dinos = None

    return (
        point_sampling_broadcast,
        rays_dir,
        rgbs,
        dinos
    )


@torch.no_grad()
def generate_all_possible_rays_with_dino(
    model: GaussianModel,
    dino_features: np.ndarray,
    num_viewdirs_per_chunk=10240,
    sample_quadricell_targets=50,
):
    all_points = model.get_xyz

    # get ellipsoid subsample
    scale_all = model.get_scaling
    mask_valid = mask_degraded_ellipsoids(
        scale_all[..., 0],
        scale_all[..., 1],
        scale_all[..., 2],
    )
    valid_num_elements = torch.count_nonzero(mask_valid).item()
    point_ellipsoid_idx = torch.randperm(
        valid_num_elements, dtype=torch.long, device=all_points.device
    )[: min(1000, valid_num_elements)]
    point_sampling = all_points[mask_valid][point_ellipsoid_idx]
    
    # dino_features_sampling = dino_features[mask_valid][point_ellipsoid_idx]
    # Process dino features in chunks to avoid CUDA OOM
    if isinstance(dino_features, torch.Tensor):
        # Get valid indices first
        valid_indices = torch.where(mask_valid)[0]
        # Then select only the indices we need
        selected_indices = valid_indices[point_ellipsoid_idx]
        # Process in chunks
        dino_features_sampling = torch.empty(
            (point_ellipsoid_idx.shape[0], dino_features.shape[1]), 
            dtype=dino_features.dtype, 
            device=dino_features.device
        )
        chunk_size = 100  # Adjust based on available memory
        for i in range(0, selected_indices.shape[0], chunk_size):
            end_idx = min(i + chunk_size, selected_indices.shape[0])
            dino_features_sampling[i:end_idx] = dino_features[selected_indices[i:end_idx]]
    else:
        # For numpy arrays
        valid_indices = np.where(mask_valid.cpu().numpy())[0]
        selected_indices = valid_indices[point_ellipsoid_idx.cpu().numpy()]
        dino_features_sampling = torch.tensor(
            dino_features[selected_indices], 
            device=point_sampling.device
        )

    pts_per_chunk = 2500
    chunks = torch.split(
        torch.arange(
            0,
            point_sampling.shape[0],
            device=point_sampling.device,
            dtype=torch.long,
        ),
        pts_per_chunk,
    )
    computed_normals = []
    for chunk in chunks:
        computed_normals.append(
            compute_normals(point_sampling[chunk], point_sampling, k_neighbors=20)
        )
    point_normals = torch.cat(computed_normals, dim=0)

    scale = model.get_scaling[mask_valid][point_ellipsoid_idx]
    points, ellipsoid_id = compute_quadricell_centers(
        scale[..., 0],
        scale[..., 1],
        scale[..., 2],
        target_points=sample_quadricell_targets,
    )

    sampling_cov = model.get_covariance_mat()[mask_valid][point_ellipsoid_idx]
    sampling_rot = model.get_rotation_mat()[mask_valid][point_ellipsoid_idx]
    (
        point_sampling_broadcast,
        rotated_directions,
        point_ellipsoid_idx_broadcast,
    ) = mask_and_compute_rays(
        points,
        ellipsoid_id,
        point_normals,
        point_sampling,
        sampling_cov,
        sampling_rot,
        direction_mode="isocell",
    )
    dino_features_broadcast = dino_features_sampling[point_ellipsoid_idx_broadcast]

    # the function is the same but its real use is to display the selected viewdirs
    point_sampling_broadcast = point_sampling_broadcast.reshape(
        -1, point_sampling_broadcast.shape[-1]
    )
    point_ellipsoid_idx_broadcast = point_ellipsoid_idx_broadcast.reshape(-1)
    original_id_ellipsoid_idx = torch.arange(
        0,
        all_points.shape[0],
        dtype=torch.long,
        device=point_ellipsoid_idx_broadcast.device,
    )[mask_valid][point_ellipsoid_idx][point_ellipsoid_idx_broadcast]
    rays_dir = rotated_directions.reshape(-1, rotated_directions.shape[-1])

    pts_per_chunk = num_viewdirs_per_chunk
    chunks = torch.split(
        torch.arange(
            0,
            point_sampling_broadcast.shape[0],
            device=point_sampling.device,
            dtype=torch.long,
        ),
        pts_per_chunk,
    )

    shs_view = model.get_features.transpose(1, 2).view(
        -1, 3, (model.max_sh_degree + 1) ** 2
    )[original_id_ellipsoid_idx]

    rgbs = []

    for chunk in chunks:
        chunk_sh_view = shs_view[chunk]
        line_direction = rays_dir[chunk]

        rgb = evaluate_viewdirs_color(
            chunk_sh_view, line_direction, model.active_sh_degree
        )
        rgbs.append(rgb)
    rgbs = torch.cat(rgbs, dim=0)

    return (
        point_sampling_broadcast,
        rays_dir,
        rgbs,
        dino_features_broadcast,
    )


def save_ray_visualization(ray_origins, ray_directions, intersect_points):
    # Create vertices for the ply file
    # Each ray is represented by two vertices: start and end points
    num_rays = intersect_points.shape[0]
    vertices = np.zeros((num_rays * 2, 3), dtype=np.float32)
    
    # Create rays from intersect points to sampled positions
    ray_vectors = ray_origins - intersect_points
    
    # Normalize ray vectors
    ray_lengths = torch.norm(ray_vectors, dim=1, keepdim=True)
    ray_directions = ray_vectors / (ray_lengths + 1e-10)
    
    # Move tensors to CPU for numpy conversion
    intersect_points_np = intersect_points.cpu().numpy()
    ray_directions_np = ray_directions.cpu().numpy()
    
    # Fill in the vertices
    vertices[0::2] = intersect_points_np  # Start points (even indices)
    vertices[1::2] = ray_origins.cpu().numpy()  # End points (odd indices)
    
    # Create edges connecting start and end points
    edges = np.zeros((num_rays, 2), dtype=np.int32)
    for i in range(num_rays):
        edges[i] = [i*2, i*2+1]  # Connect consecutive vertices
    
    # Create colors for visualization (red for rays)
    colors = np.zeros((num_rays * 2, 3), dtype=np.uint8)
    colors[:, 0] = 255  # Red color
    
    # Create point cloud for vertices
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)
    pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)  # Normalize colors to [0,1]
    
    # Create line set for edges
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(vertices)
    line_set.lines = o3d.utility.Vector2iVector(edges)
    
    # Set line colors (blue)
    line_colors = np.zeros((num_rays, 3), dtype=np.float64)
    line_colors[:, 2] = 1.0  # Blue color
    line_set.colors = o3d.utility.Vector3dVector(line_colors)
    
    # Save the line set to a ply file
    output_path = "ray_visualization.ply"
    o3d.io.write_line_set(output_path, line_set)
    
    print(f"Ray visualization saved to {output_path}")
    print(f"Number of valid rays: {num_rays}")

@torch.no_grad()
def generate_all_possible_rays_from_navigable_positions(
    model: GaussianModel,
    navigable_positions, # [n, 3]
    num_viewdirs=10240,
    num_viewdirs_per_chunk=10240,
    sample_quadricell_targets=50,
):
    all_points = model.get_xyz
    navigable_positions = navigable_positions.to(all_points.device)

    if num_viewdirs > navigable_positions.shape[0]:
        # Sample with replacement if we need more points than available
        indices = torch.randint(0, navigable_positions.shape[0], (num_viewdirs,), device=navigable_positions.device)
        sampled_positions = navigable_positions[indices]
    else:
        # Sample without replacement if we have enough points
        indices = torch.randperm(navigable_positions.shape[0], device=navigable_positions.device)[:num_viewdirs]
        sampled_positions = navigable_positions[indices]

    noise_scale = 0.01  # Scale of the noise relative to scene extent
    scene_extent = torch.max(torch.abs(all_points.max(dim=0).values - all_points.min(dim=0).values))
    noise = torch.randn_like(sampled_positions) * noise_scale * scene_extent
    
    # Apply the noise to the sampled positions
    sampled_positions = (sampled_positions + noise).float()
    ray_dirs = torch.randn(num_viewdirs, 3, device=navigable_positions.device)
    ray_dirs = ray_dirs / torch.linalg.norm(ray_dirs, dim=-1, keepdim=True)

    intersect_point_indices = model.find_ray_point_intersections_gpu(sampled_positions, ray_dirs)
    intersect_mask = intersect_point_indices >= 0
    valid_sampled_positions = sampled_positions[intersect_mask]
    valid_ray_dirs = ray_dirs[intersect_mask]
    valid_intersect_point_indices = intersect_point_indices[intersect_mask]
    valid_intersect_points = all_points[valid_intersect_point_indices]
    
    # save_ray_visualization(valid_sampled_positions, valid_ray_dirs, valid_intersect_points)

    shs_view = model.get_features.transpose(1, 2).view(
        -1, 3, (model.max_sh_degree + 1) ** 2
    )[valid_intersect_point_indices]

    rgb = evaluate_viewdirs_color(
        shs_view, valid_ray_dirs, model.active_sh_degree
    )

    return (
        valid_intersect_points,
        valid_ray_dirs,
        rgb
    )