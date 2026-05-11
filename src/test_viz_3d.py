import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as patches
from genome import Genome
from grid import Grid
from morphogen_display import MorphogenDisplay
from neuron_graph_display import NeuronGraphDisplay
import numpy as np
import random
from PIL import Image
import glob

def save_morphogen_3d_separate(grid, output_dir, suffix="", threshold=0.05):
    """Save separate 3D scatter plots for each morphogen.
    
    Args:
        grid: The grid with morphogen data
        output_dir: Directory to save the image
        suffix: Suffix for the filename
        threshold: Minimum concentration to display a point (filters noise)
    """
    if not grid.is_3d:
        print("Skipping 3D morphogen plots - grid is not 3D")
        return None
    
    num_morphogens = grid.num_morphogens
    
    # Colormaps for each morphogen
    cmaps = ['Reds', 'Greens', 'Blues', 'Purples', 'Oranges', 'YlOrBr']
    
    # Create figure with one 3D subplot per morphogen (2 rows if > 3 morphogens)
    cols = min(num_morphogens, 4)
    rows = (num_morphogens + cols - 1) // cols
    
    fig = plt.figure(figsize=(5 * cols, 5 * rows))
    
    for morph_idx in range(num_morphogens):
        ax = fig.add_subplot(rows, cols, morph_idx + 1, projection='3d')
        
        morph_data = grid.get_morphogen_array(morph_idx)
        
        # Find all points above threshold
        xs, ys, zs, values = [], [], [], []
        for x in range(grid.size_x):
            for y in range(grid.size_y):
                for z in range(grid.size_z):
                    val = morph_data[x, y, z]
                    if val > threshold:
                        xs.append(x)
                        ys.append(y)
                        zs.append(z)
                        values.append(val)
        
        if xs:
            values = np.array(values)
            cmap_name = cmaps[morph_idx % len(cmaps)]
            
            # Size proportional to concentration
            sizes = values * 200 + 20
            
            scatter = ax.scatter(xs, ys, zs, c=values, cmap=cmap_name,
                                s=sizes, alpha=0.7, edgecolors='none')
            plt.colorbar(scatter, ax=ax, shrink=0.6, label='Concentration')
        
        ax.set_xlim(0, grid.size_x)
        ax.set_ylim(0, grid.size_y)
        ax.set_zlim(0, grid.size_z)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'M{morph_idx} ({"Division" if morph_idx == 0 else "Diff." if morph_idx == 1 else "Axon" if morph_idx == 2 else "Connect"})')
        
        # Set equal aspect ratio for all axes
        ax.set_box_aspect([1, 1, 1])
    
    plt.tight_layout()
    filename = f'morphogen_3d_separate{suffix}.png'
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def save_morphogen_2d_projections(grid, output_dir, suffix=""):
    """Save 2D projection views of 3D morphogen data with cell markers."""
    if not grid.is_3d:
        print("Skipping 2D projections - grid is not 3D")
        return None
        
    num_morphogens = grid.num_morphogens
    
    # Get cell positions for overlay
    neuron_positions = []
    progenitor_positions = []
    for cell_id in grid.get_cell_ids():
        pos = grid.get_cell_position(cell_id)
        if grid.is_neuron(cell_id):
            neuron_positions.append(pos)
        elif grid.is_progenitor(cell_id):
            progenitor_positions.append(pos)
    
    # Colormaps that show gradation better than 'hot'
    cmaps = ['Reds', 'Greens', 'Blues', 'Purples', 'Oranges']
    
    # Create figure with projections
    fig, axes = plt.subplots(3, num_morphogens, figsize=(num_morphogens * 4, 12))
    if num_morphogens == 1:
        axes = axes.reshape(3, 1)
    
    for morph_idx in range(num_morphogens):
        morph_data = grid.get_morphogen_array(morph_idx)
        cmap = cmaps[morph_idx % len(cmaps)]
        
        # Calculate adaptive vmax based on actual data
        vmax = max(0.1, np.max(morph_data))
        
        # XY projection (average over Z) - should be size_x × size_y
        xy_proj = np.mean(morph_data, axis=2)
        im = axes[0, morph_idx].imshow(xy_proj, cmap=cmap, vmin=0, vmax=vmax, aspect='equal')
        axes[0, morph_idx].set_title(f'M{morph_idx} - XY (top view)')
        axes[0, morph_idx].set_xlabel('Y')
        axes[0, morph_idx].set_ylabel('X')
        plt.colorbar(im, ax=axes[0, morph_idx])
        # Add cell borders (projected to XY plane) - same style as 2D display
        from matplotlib.cm import get_cmap
        try:
             cmap_func = get_cmap(cmap)
        except:
             cmap_func = plt.get_cmap(cmap)

        for pos in neuron_positions:
            morph_val = np.mean(morph_data[pos[0], pos[1], :])
            norm_val = morph_val / vmax if vmax > 0 else 0
            cell_color = cmap_func(norm_val)[:3]
            border_color = tuple(1 - c for c in cell_color)
            rect = patches.Rectangle(
                (pos[1] - 0.5, pos[0] - 0.5), 1, 1,
                linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle='-'
            )
            axes[0, morph_idx].add_patch(rect)
        for pos in progenitor_positions:
            morph_val = np.mean(morph_data[pos[0], pos[1], :])
            norm_val = morph_val / vmax if vmax > 0 else 0
            cell_color = cmap_func(norm_val)[:3]
            border_color = tuple(1 - c for c in cell_color)
            rect = patches.Rectangle(
                (pos[1] - 0.5, pos[0] - 0.5), 1, 1,
                linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle=':'
            )
            axes[0, morph_idx].add_patch(rect)
        
        # XZ projection (average over Y) - should be size_x × size_z
        xz_proj = np.mean(morph_data, axis=1)
        im = axes[1, morph_idx].imshow(xz_proj, cmap=cmap, vmin=0, vmax=vmax, aspect='equal')
        axes[1, morph_idx].set_title(f'M{morph_idx} - XZ (front view)')
        axes[1, morph_idx].set_xlabel('Z')
        axes[1, morph_idx].set_ylabel('X')
        plt.colorbar(im, ax=axes[1, morph_idx])
        # Add cell borders (projected to XZ plane)
        for pos in neuron_positions:
            morph_val = np.mean(morph_data[pos[0], :, pos[2]])
            norm_val = morph_val / vmax if vmax > 0 else 0
            cell_color = cmap_func(norm_val)[:3]
            border_color = tuple(1 - c for c in cell_color)
            rect = patches.Rectangle(
                (pos[2] - 0.5, pos[0] - 0.5), 1, 1,
                linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle='-'
            )
            axes[1, morph_idx].add_patch(rect)
        for pos in progenitor_positions:
            morph_val = np.mean(morph_data[pos[0], :, pos[2]])
            norm_val = morph_val / vmax if vmax > 0 else 0
            cell_color = cmap_func(norm_val)[:3]
            border_color = tuple(1 - c for c in cell_color)
            rect = patches.Rectangle(
                (pos[2] - 0.5, pos[0] - 0.5), 1, 1,
                linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle=':'
            )
            axes[1, morph_idx].add_patch(rect)
        
        # YZ projection (average over X) - should be size_y × size_z
        yz_proj = np.mean(morph_data, axis=0)
        im = axes[2, morph_idx].imshow(yz_proj, cmap=cmap, vmin=0, vmax=vmax, aspect='equal')
        axes[2, morph_idx].set_title(f'M{morph_idx} - YZ (side view)')
        axes[2, morph_idx].set_xlabel('Z')
        axes[2, morph_idx].set_ylabel('Y')
        plt.colorbar(im, ax=axes[2, morph_idx])
        # Add cell borders (projected to YZ plane)
        for pos in neuron_positions:
            morph_val = np.mean(morph_data[:, pos[1], pos[2]])
            norm_val = morph_val / vmax if vmax > 0 else 0
            cell_color = cmap_func(norm_val)[:3]
            border_color = tuple(1 - c for c in cell_color)
            rect = patches.Rectangle(
                (pos[2] - 0.5, pos[1] - 0.5), 1, 1,
                linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle='-'
            )
            axes[2, morph_idx].add_patch(rect)
        for pos in progenitor_positions:
            morph_val = np.mean(morph_data[:, pos[1], pos[2]])
            norm_val = morph_val / vmax if vmax > 0 else 0
            cell_color = cmap_func(norm_val)[:3]
            border_color = tuple(1 - c for c in cell_color)
            rect = patches.Rectangle(
                (pos[2] - 0.5, pos[1] - 0.5), 1, 1,
                linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle=':'
            )
            axes[2, morph_idx].add_patch(rect)
    
    plt.tight_layout()
    filename = f'morphogen_2d_projections{suffix}.png'
    projection_file = os.path.join(output_dir, filename)
    plt.savefig(projection_file, dpi=150)
    plt.close(fig)
    return projection_file


def plot_network_physical_3d(grid, trajectories=None, output_path=None, weight_threshold=0.1, show_axons=True, 
                              interpolated_positions=None):
    """
    Plot the network in physical 3D space with trajectories and weighted edges.
    
    Args:
        grid: The Grid object containing neurons and connections.
        trajectories: Dict mapping cell_id to list of (x,y,z) positions history.
        output_path: If provided, save the plot to this path.
        weight_threshold: Minimum weight to display an edge.
        show_axons: Whether to visualize axons (not just straight line connections).
        interpolated_positions: Dict mapping cell_id to (x,y,z) for smooth interpolation override.
    """
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 1. Plot Neurons
    neuron_ids = grid.get_neuron_ids()
    
    # Determine which neurons have connections (for visual distinction)
    source_indices, target_indices = grid.neuron_connections.nonzero()
    connected_neuron_ids = set()
    for s_idx, t_idx in zip(source_indices, target_indices):
        connected_neuron_ids.add(s_idx + 1)  # source
        connected_neuron_ids.add(t_idx + 1)  # target
    
    xs, ys, zs = [], [], []
    colors = []
    sizes = []
    connected_xs, connected_ys, connected_zs = [], [], []
    isolated_xs, isolated_ys, isolated_zs = [], [], []
    
    for nid in neuron_ids:
        # Use interpolated position if provided, otherwise use actual grid position
        if interpolated_positions and nid in interpolated_positions:
            pos = interpolated_positions[nid]
        else:
            pos = grid.get_cell_position(nid)
        
        if pos:
            # Categorize as connected or isolated
            if nid in connected_neuron_ids:
                connected_xs.append(pos[0])
                connected_ys.append(pos[1])
                connected_zs.append(pos[2])
            else:
                isolated_xs.append(pos[0])
                isolated_ys.append(pos[1])
                isolated_zs.append(pos[2])
    
    # Plot connected neurons in blue
    if connected_xs:
        ax.scatter(connected_xs, connected_ys, connected_zs, c='blue', s=100, 
                  alpha=0.8, label='Connected Neurons', edgecolors='white')
    
    # Plot isolated neurons in orange/red to make them visible
    if isolated_xs:
        ax.scatter(isolated_xs, isolated_ys, isolated_zs, c='orange', s=120, 
                  alpha=0.9, label='Isolated Neurons', edgecolors='red', linewidths=2)
    
    # 2. Plot Trajectories
    if trajectories:
        for nid, path in trajectories.items():
            if nid in neuron_ids and len(path) > 1:
                path = np.array(path)
                # Plot trajectory line
                ax.plot(path[:, 0], path[:, 1], path[:, 2], c='cyan', alpha=0.3, linewidth=1, linestyle='--')
                # Mark start point
                ax.scatter([path[0, 0]], [path[0, 1]], [path[0, 2]], c='cyan', s=20, alpha=0.5, marker='x')

    # 3. Plot Connections (Edges)
    # Get connections from sparse matrix
    source_indices, target_indices = grid.neuron_connections.nonzero()
    weights = grid.neuron_connections[source_indices, target_indices].toarray().flatten()
    
    max_weight = weights.max() if len(weights) > 0 else 1.0
    
    for s_idx, t_idx, w in zip(source_indices, target_indices, weights):
        if w < weight_threshold:
            continue
            
        # Convert indices to cell IDs (1-based)
        source_id = s_idx + 1
        target_id = t_idx + 1
        
        # Use interpolated positions if provided
        if interpolated_positions and source_id in interpolated_positions:
            pos_s = interpolated_positions[source_id]
        else:
            pos_s = grid.get_cell_position(source_id)
        
        if interpolated_positions and target_id in interpolated_positions:
            pos_t = interpolated_positions[target_id]
        else:
            pos_t = grid.get_cell_position(target_id)
        
        if pos_s and pos_t:
            # Scale linewidth by weight
            linewidth = 0.5 + 4.0 * (w / max_weight)
            alpha = 0.3 + 0.7 * (w / max_weight)
            
            ax.plot([pos_s[0], pos_t[0]], 
                    [pos_s[1], pos_t[1]], 
                    [pos_s[2], pos_t[2]], 
                    c='red', alpha=alpha, linewidth=linewidth)

    # Setup Axes
    ax.set_xlim(0, grid.size_x)
    ax.set_ylim(0, grid.size_y)
    ax.set_zlim(0, grid.size_z)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    num_connected = len(connected_xs) if connected_xs else 0
    num_isolated = len(isolated_xs) if isolated_xs else 0
    ax.set_title(f'Neuron Migration & Connectivity (Total: {len(neuron_ids)}, Connected: {num_connected}, Isolated: {num_isolated})')
    
    # Ensure equal aspect ratio
    ax.set_box_aspect([1, 1, 1])
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()

def create_interesting_genome():
    """Create a genome with parameters tuned for interesting 3D growth patterns."""
    
    # Grid size: 10x10x10 for square projections
    size = 10
    num_morphogens = 4
    
    # Secretion rates - cells need to secrete morphogens to trigger growth
    progenitor_secretion_rates = np.array([0.8, 0.3, 0.5, 0.4])
    neuron_secretion_rates = np.array([0.1, 0.6, 0.7, 0.6])
    
    # Inhibition matrix
    inhibition_matrix = np.array([
        [0.0, 0.1, 0.0, 0.0],
        [0.1, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.1],
        [0.0, 0.0, 0.1, 0.0],
    ])
    
    # 3D diffusion patterns
    def create_diffusion_pattern():
        pattern = np.ones((3, 3, 3)) / 27
        pattern[1, 1, 1] = 0.15
        return pattern / pattern.sum()
    
    diffusion_patterns = [create_diffusion_pattern() for _ in range(num_morphogens)]
    
    return Genome(
        max_growth_steps=300,
        size_x=size,
        size_y=size,
        size_z=size,
        diffusion_rate=0.15,
        num_morphogens=num_morphogens,
        division_threshold=0.15,
        cell_differentiation_threshold=0.25,
        axon_growth_threshold=0.2,
        max_axon_length=4,
        axon_connect_threshold=0.3,
        self_connect_isolated_neurons_fraction=0.3,
        weight_adjustment_target=0.5,
        weight_adjustment_rate=0.05,
        progenitor_secretion_rates=progenitor_secretion_rates,
        neuron_secretion_rates=neuron_secretion_rates,
        inhibition_matrix=inhibition_matrix,
        diffusion_patterns=diffusion_patterns,
    )


def create_mock_grid_with_data(genome, target_neurons=20, target_edges=30):
    """Create a grid and populate it with interesting mock data for visualization."""
    grid = Grid(genome)
    
    center = genome.size_x // 2
    
    # Add a few progenitor cells in a small cluster (for visual interest)
    positions_progenitor = [
        (center, center, center),
        (center+1, center, center),
        (center, center+1, center),
    ]
    
    for pos in positions_progenitor:
        grid.add_cell(pos, "progenitor")
    
    # Add neurons in a distributed pattern - limit to target_neurons
    neuron_positions = []
    
    # Create a set of candidate positions spread across the grid
    candidates = []
    for x in range(1, genome.size_x - 1, 2):
        for y in range(1, genome.size_y - 1, 2):
            for z in range(1, genome.size_z - 1, 2):
                # Skip center cluster area
                if abs(x - center) <= 1 and abs(y - center) <= 1 and abs(z - center) <= 1:
                    continue
                candidates.append((x, y, z))
    
    # Randomly select target_neurons positions
    np.random.seed(42)  # For reproducibility
    selected_indices = np.random.choice(len(candidates), min(target_neurons, len(candidates)), replace=False)
    
    for idx in selected_indices:
        pos = candidates[idx]
        grid.add_cell(pos, "neuron")
        neuron_positions.append(pos)
    
    # Create morphogen gradients for impressive visualization
    # M0 (division): Central sphere gradient
    for x in range(genome.size_x):
        for y in range(genome.size_y):
            for z in range(genome.size_z):
                dist = np.sqrt((x - center)**2 + (y - center)**2 + (z - center)**2)
                grid._M[0, x, y, z] = np.exp(-dist**2 / 8) * 0.9
    
    # M1 (differentiation): Gradient from top to bottom
    for x in range(genome.size_x):
        for y in range(genome.size_y):
            for z in range(genome.size_z):
                grid._M[1, x, y, z] = (z / genome.size_z) * 0.8 + 0.1
    
    # M2 (axon guidance): Multiple hotspots
    hotspots = [(2, 2, 2), (7, 7, 7), (2, 7, 5), (7, 2, 5)]
    for x in range(genome.size_x):
        for y in range(genome.size_y):
            for z in range(genome.size_z):
                max_val = 0
                for hx, hy, hz in hotspots:
                    dist = np.sqrt((x - hx)**2 + (y - hy)**2 + (z - hz)**2)
                    val = np.exp(-dist**2 / 4) * 0.85
                    max_val = max(max_val, val)
                grid._M[2, x, y, z] = max_val
    
    # M3 (connection): Ring pattern around center
    for x in range(genome.size_x):
        for y in range(genome.size_y):
            for z in range(genome.size_z):
                dist_xy = np.sqrt((x - center)**2 + (y - center)**2)
                ring_val = np.exp(-(dist_xy - 3)**2 / 2) * 0.7
                z_factor = 1 - abs(z - center) / center * 0.5
                grid._M[3, x, y, z] = ring_val * z_factor
    
    # Create neuron connections - ensure better connectivity
    neuron_ids = list(grid.get_neuron_ids())
    
    # First, ensure each neuron has at least one connection (to avoid total isolation)
    # Create a minimal spanning-like structure first
    if len(neuron_ids) > 1:
        # Connect neurons in a chain to ensure connectivity
        for i in range(len(neuron_ids) - 1):
            id1, id2 = neuron_ids[i], neuron_ids[i + 1]
            pos1 = grid.get_cell_position(id1)
            pos2 = grid.get_cell_position(id2)
            if pos1 and pos2:
                # Base weight for connectivity
                base_weight = 0.3
                grid.neuron_connections[id1 - 1, id2 - 1] = base_weight
                # Sometimes add reverse
                if np.random.random() < 0.5:
                    grid.neuron_connections[id2 - 1, id1 - 1] = base_weight
    
    # Then add additional connections up to target_edges
    potential_edges = []
    for i, id1 in enumerate(neuron_ids):
        pos1 = grid.get_cell_position(id1)
        for id2 in neuron_ids:
            if id1 == id2:
                continue
            # Skip if already connected (check both directions)
            if (grid.neuron_connections[id1 - 1, id2 - 1] > 0 or 
                grid.neuron_connections[id2 - 1, id1 - 1] > 0):
                continue
                
            pos2 = grid.get_cell_position(id2)
            dist = np.sqrt(sum((a - b)**2 for a, b in zip(pos1, pos2)))
            
            if dist <= 6:  # Within connection range
                # Quality based on morphogen and distance
                morph_val = grid._M[3, pos2[0], pos2[1], pos2[2]]
                quality = morph_val / (1 + dist * 0.3)
                potential_edges.append((id1, id2, quality, dist, pos1, pos2))
    
    # Sort by quality and add up to target_edges (minus what we already added)
    potential_edges.sort(key=lambda x: x[2], reverse=True)
    edges_added = grid.neuron_connections.nnz  # Count existing edges
    
    for id1, id2, quality, dist, pos1, pos2 in potential_edges:
        if edges_added >= target_edges:
            break
            
        # Weight based on quality
        weight = quality * 0.8 + 0.2
        grid.neuron_connections[id1 - 1, id2 - 1] = weight
        edges_added += 1
        
        # Sometimes add reverse connection (but count towards limit)
        if edges_added < target_edges and np.random.random() < 0.3:
            weight2 = grid._M[3, pos1[0], pos1[1], pos1[2]] * 0.8 + 0.2
            grid.neuron_connections[id2 - 1, id1 - 1] = weight2
            edges_added += 1
    
    return grid


def interpolate_positions(prev_positions, curr_positions, neuron_ids, t):
    """
    Interpolate neuron positions between previous and current states.
    
    Args:
        prev_positions: Dict mapping neuron_id to (x, y, z) position
        curr_positions: Dict mapping neuron_id to (x, y, z) position
        neuron_ids: List of neuron IDs
        t: Interpolation factor (0.0 = prev, 1.0 = curr)
    
    Returns:
        Dict mapping neuron_id to interpolated (x, y, z) position
    """
    interpolated = {}
    for nid in neuron_ids:
        prev_pos = prev_positions.get(nid)
        curr_pos = curr_positions.get(nid)
        
        if prev_pos and curr_pos:
            # Linear interpolation
            interp_pos = (
                prev_pos[0] + (curr_pos[0] - prev_pos[0]) * t,
                prev_pos[1] + (curr_pos[1] - prev_pos[1]) * t,
                prev_pos[2] + (curr_pos[2] - prev_pos[2]) * t
            )
            interpolated[nid] = interp_pos
        elif curr_pos:
            # If no previous position, use current
            interpolated[nid] = curr_pos
        elif prev_pos:
            # If no current position, use previous
            interpolated[nid] = prev_pos
    
    return interpolated


def create_gif_from_frames(frame_dir, output_path, duration=100, loop=0):
    """
    Create a GIF animation from a sequence of PNG frames.
    
    Args:
        frame_dir: Directory containing the frame images
        output_path: Path to save the GIF
        duration: Frame duration in milliseconds
        loop: Number of loops (0 = infinite)
    """
    # Get all migration frame images sorted by frame number
    frame_pattern = os.path.join(frame_dir, "migration_frame_*.png")
    frame_files = sorted(glob.glob(frame_pattern))
    
    # Fallback to old naming if new pattern doesn't match
    if not frame_files:
        frame_pattern = os.path.join(frame_dir, "migration_step_*.png")
        frame_files = sorted(glob.glob(frame_pattern))
    
    if not frame_files:
        print(f"Warning: No frames found matching {frame_pattern}")
        return None
    
    print(f"Creating GIF from {len(frame_files)} frames...")
    
    # Load all images
    images = []
    for frame_file in frame_files:
        try:
            img = Image.open(frame_file)
            images.append(img.copy())
            img.close()
        except Exception as e:
            print(f"Warning: Could not load {frame_file}: {e}")
            continue
    
    if not images:
        print("Error: No valid images to create GIF")
        return None
    
    # Save as GIF
    try:
        images[0].save(
            output_path,
            save_all=True,
            append_images=images[1:],
            duration=duration,
            loop=loop,
            optimize=True
        )
        print(f"GIF created successfully: {output_path}")
        return output_path
    except Exception as e:
        print(f"Error creating GIF: {e}")
        return None


def test_visualization():
    print("Setting up 3D visualization test with mock migration...")
    
    # Output directory
    assets_dir = os.path.join("notes", "Assets")
    os.makedirs(assets_dir, exist_ok=True)
    
    # Setup Genome and Grid
    genome = create_interesting_genome()
    grid = create_mock_grid_with_data(genome, target_neurons=25, target_edges=40)
    
    # Mock Simulation Config
    simulation_steps = 30
    frames_per_step = 5  # Number of interpolated frames between each step
    trajectory_history = {nid: [grid.get_cell_position(nid)] for nid in grid.get_neuron_ids()}
    frame_counter = 0
    
    print(f"Starting mock migration simulation for {simulation_steps} steps...")
    print(f"Generating {frames_per_step} interpolated frames per step for smooth animation...")
    
    # Save initial state
    prev_positions = {nid: grid.get_cell_position(nid) for nid in grid.get_neuron_ids()}
    plot_network_physical_3d(grid, trajectory_history, 
                           os.path.join(assets_dir, f"migration_frame_{frame_counter:04d}.png"), 
                           weight_threshold=0.1)
    frame_counter += 1
    
    # Simulation Loop
    for step in range(1, simulation_steps + 1):
        neuron_ids = list(grid.get_neuron_ids())
        random.shuffle(neuron_ids)
        
        # Store previous positions for interpolation
        prev_positions = {nid: grid.get_cell_position(nid) for nid in neuron_ids}
        moves_made = 0
        
        for nid in neuron_ids:
            current_pos = grid.get_cell_position(nid)
            if not current_pos: continue
                
            # Random drift: Pick a random neighbor
            neighbors = grid.get_neighbors(current_pos)
            
            # Simple heuristic: move if neighbor is empty and random chance
            if neighbors and random.random() < 0.3: # 30% chance to move
                target_pos = random.choice(neighbors)
                
                # Check if empty (using grid internals for mock purposes)
                # Note: This is skipping proper API for speed in this mock script
                is_occupied = (grid._neurons[target_pos] != 0) or (grid._progenitors[target_pos] != 0)
                
                if not is_occupied:
                    # Update grid state
                    grid._neurons[current_pos] = 0
                    grid._neurons[target_pos] = nid
                    grid._cell_positions[nid] = target_pos
                    
                    # Update trajectory
                    trajectory_history[nid].append(target_pos)
                    moves_made += 1
                else:
                    trajectory_history[nid].append(current_pos) # Stayed put
            else:
                 trajectory_history[nid].append(current_pos) # Stayed put
        
        # Randomly update edge weights to simulate activity
        # But keep them above threshold to maintain visibility
        source_indices, target_indices = grid.neuron_connections.nonzero()
        min_weight = 0.12  # Keep above display threshold
        for i in range(len(source_indices)):
            s, t = source_indices[i], target_indices[i]
            current_weight = grid.neuron_connections[s, t]
            # Drift weight, but ensure it stays visible
            change = (random.random() - 0.5) * 0.08  # Reduced change amount
            new_weight = max(min_weight, min(1.0, current_weight + change))
            grid.neuron_connections[s, t] = new_weight
        
        # Get current positions after movement
        curr_positions = {nid: grid.get_cell_position(nid) for nid in neuron_ids}
        
        # Generate interpolated frames for smooth animation
        for interp_frame in range(frames_per_step):
            t = (interp_frame + 1) / frames_per_step  # 0.2, 0.4, 0.6, 0.8, 1.0
            
            # Interpolate positions
            interpolated_pos = interpolate_positions(prev_positions, curr_positions, neuron_ids, t)
            
            # Save interpolated frame
            output_filename = f"migration_frame_{frame_counter:04d}.png"
            save_path = os.path.join(assets_dir, output_filename)
            plot_network_physical_3d(grid, trajectory_history, save_path, 
                                    weight_threshold=0.1,  # Lower threshold to show more connections
                                    interpolated_positions=interpolated_pos)
            frame_counter += 1
            
        print(f"Step {step}: Moved {moves_made} neurons. Generated {frames_per_step} interpolated frames.")
        
    print(f"Done! Generated {frame_counter} total frames (including interpolations) to {assets_dir}")
    
    # Create GIF animation with faster frame rate for smooth motion
    gif_path = os.path.join(assets_dir, "migration_animation.gif")
    create_gif_from_frames(assets_dir, gif_path, duration=50, loop=0)  # Faster frame rate for smooth animation
    print(f"Smooth animation saved to: {gif_path}")

if __name__ == "__main__":
    test_visualization()
