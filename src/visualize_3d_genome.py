#!/usr/bin/env python3
"""
Enhanced 3D Genome Visualization Script

Creates improved visualizations for 3D neural development experiments with:
- Better color normalization for even saturation across morphogens
- Cleaner 2D projections using max projection
- Improved combined 3D views with better contrast
- Side-by-side 2D/3D comparison support

Usage:
    python visualize_3d_genome.py <path_to_best_genome.json> [--output-dir DIR]
    python visualize_3d_genome.py --compare <2d_genome.json> <3d_genome.json>
"""

import os
import sys
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.gridspec as gridspec

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from genome import Genome
from grid import Grid


# Custom colormaps with better perceptual uniformity
def create_custom_colormaps():
    """Create custom colormaps with better saturation and clarity."""
    # Red colormap - from white to deep red
    red_colors = ['#ffffff', '#fff5f5', '#fee0e0', '#fcc', '#f99', '#f66', '#e33', '#c00', '#900']
    red_cmap = LinearSegmentedColormap.from_list('custom_red', red_colors, N=256)

    # Green colormap - from white to deep green
    green_colors = ['#ffffff', '#f5fff5', '#e0fee0', '#cfc', '#9f9', '#6c6', '#3a3', '#080', '#050']
    green_cmap = LinearSegmentedColormap.from_list('custom_green', green_colors, N=256)

    # Blue colormap - from white to deep blue
    blue_colors = ['#ffffff', '#f5f5ff', '#e0e0fe', '#ccf', '#99f', '#66f', '#33e', '#00c', '#009']
    blue_cmap = LinearSegmentedColormap.from_list('custom_blue', blue_colors, N=256)

    # Purple colormap - from white to deep purple
    purple_colors = ['#ffffff', '#faf5ff', '#f0e0fe', '#e0c0f0', '#c090d0', '#a060b0', '#803090', '#600070', '#400050']
    purple_cmap = LinearSegmentedColormap.from_list('custom_purple', purple_colors, N=256)

    # Orange colormap - from white to deep orange
    orange_colors = ['#ffffff', '#fff8f0', '#ffeecc', '#ffd699', '#ffb866', '#ff9933', '#e67300', '#b35900', '#804000']
    orange_cmap = LinearSegmentedColormap.from_list('custom_orange', orange_colors, N=256)

    return [red_cmap, green_cmap, blue_cmap, purple_cmap, orange_cmap]


def run_simulation_to_end(genome):
    """Run simulation and return final grid state."""
    grid = Grid(genome)
    grid.run_simulation(verbose=False)
    return grid


def get_cell_positions(grid):
    """Extract neuron and progenitor positions from grid."""
    neuron_positions = []
    progenitor_positions = []

    for cell_id in grid.get_cell_ids():
        pos = grid.get_cell_position(cell_id)
        if grid.is_neuron(cell_id):
            neuron_positions.append(pos)
        elif grid.is_progenitor(cell_id):
            progenitor_positions.append(pos)

    return neuron_positions, progenitor_positions


def normalize_morphogen_data(data, percentile=99):
    """
    Normalize morphogen data using percentile-based scaling.
    This prevents outliers from washing out the visualization.
    """
    if data.max() == 0:
        return data

    # Use percentile to avoid outlier effects
    vmax = np.percentile(data, percentile)
    if vmax == 0:
        vmax = data.max()

    return np.clip(data / vmax, 0, 1)


def create_rgb_projections(grid, output_dir, dpi=150):
    """
    Create combined RGB 2D projection visualizations of 3D morphogen data.

    Similar to 2D morphogen_display, shows all morphogens combined into RGB:
    - M0 = Red channel
    - M1 = Green channel
    - M2 = Blue channel

    Uses max projection along each axis for clearer gradient visibility.
    """
    if not grid.is_3d:
        print("Grid is not 3D, skipping 3D projections")
        return None

    num_morphogens = grid.num_morphogens
    neuron_positions, progenitor_positions = get_cell_positions(grid)

    # Normalize all morphogen data first
    normalized_data = []
    for morph_idx in range(num_morphogens):
        morph_data = grid.get_morphogen_array(morph_idx)
        normalized_data.append(normalize_morphogen_data(morph_data, percentile=99))

    # Create figure with 3 projections side by side
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Morphogen totals for title
    totals = [grid.get_morphogen_sum(i) for i in range(num_morphogens)]
    totals_str = '  '.join([f'M{i}: {t:.2f}' for i, t in enumerate(totals)])
    fig.suptitle(f'3D Morphogen Projections (Combined RGB)\n{totals_str}',
                 fontsize=14, fontweight='bold', y=1.02)

    projection_configs = [
        ('XY (top view)', 2, 'Y', 'X'),      # axis=2 means max over Z
        ('XZ (front view)', 1, 'Z', 'X'),    # axis=1 means max over Y
        ('YZ (side view)', 0, 'Z', 'Y'),     # axis=0 means max over X
    ]

    for idx, (title, axis, xlabel, ylabel) in enumerate(projection_configs):
        ax = axes[idx]

        # Create RGB image using "subtract from white" approach
        # Determine output shape based on projection axis
        if axis == 2:  # XY projection
            shape = (grid.size_x, grid.size_y, 3)
        elif axis == 1:  # XZ projection
            shape = (grid.size_x, grid.size_z, 3)
        else:  # YZ projection
            shape = (grid.size_y, grid.size_z, 3)

        rgb_data = np.ones(shape)

        # Subtract each morphogen's max projection from the corresponding RGB channel
        for m_idx in range(min(3, num_morphogens)):
            projection = np.max(normalized_data[m_idx], axis=axis)
            rgb_data[:, :, m_idx] -= np.clip(projection, 0, 1)

        rgb_data = np.clip(rgb_data, 0, 1)

        # Display the RGB image
        ax.imshow(rgb_data, aspect='equal', interpolation='nearest')
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)

        # Add cell markers with inverted colors (pass normalized_data for color computation)
        _add_rgb_cell_markers(ax, axis, neuron_positions, progenitor_positions,
                             rgb_data, grid, normalized_data)

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'morphogen_rgb_projections.png')
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    return save_path


def _add_rgb_cell_markers(ax, proj_axis, neuron_positions, progenitor_positions, rgb_data, grid, normalized_data):
    """Add cell markers to RGB projection with inverted colors for contrast.

    Uses the actual morphogen values at the cell's 3D position to compute
    border color, matching the 2D morphogen_display approach.
    """

    def get_marker_pos_and_color(pos, normalized_data, proj_axis):
        """Get 2D position and contrasting color for a cell marker."""
        if proj_axis == 2:  # XY projection
            x2d, y2d = pos[0], pos[1]
        elif proj_axis == 1:  # XZ projection
            x2d, y2d = pos[0], pos[2]
        else:  # YZ projection
            x2d, y2d = pos[1], pos[2]

        # Get morphogen values at the cell's actual 3D position
        # Then create "subtract from white" RGB and invert for border
        num_morphogens = len(normalized_data)

        # Build RGB from morphogen values at cell position (subtract from white)
        cell_rgb = np.ones(3)
        for m_idx in range(min(3, num_morphogens)):
            cell_rgb[m_idx] -= np.clip(normalized_data[m_idx][pos[0], pos[1], pos[2]], 0, 1)
        cell_rgb = np.clip(cell_rgb, 0, 1)

        # Invert for contrast (like 2D morphogen_display)
        border_color = 1 - cell_rgb
        border_color = np.clip(border_color, 0, 1)

        return x2d, y2d, tuple(border_color)

    # Draw neuron markers (solid border)
    for pos in neuron_positions:
        x2d, y2d, border_color = get_marker_pos_and_color(pos, normalized_data, proj_axis)
        rect = patches.Rectangle(
            (y2d - 0.5, x2d - 0.5), 1, 1,
            linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle='-'
        )
        ax.add_patch(rect)

    # Draw progenitor markers (dotted border)
    for pos in progenitor_positions:
        x2d, y2d, border_color = get_marker_pos_and_color(pos, normalized_data, proj_axis)
        rect = patches.Rectangle(
            (y2d - 0.5, x2d - 0.5), 1, 1,
            linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle=':'
        )
        ax.add_patch(rect)


def _add_cell_markers_xy(ax, neuron_positions, progenitor_positions, cmap, norm_data, vmax):
    """Add cell markers to XY projection."""
    # cmap is already a colormap object, use it directly
    cmap_func = cmap

    for pos in neuron_positions:
        morph_val = np.max(norm_data[pos[0], pos[1], :]) / vmax if vmax > 0 else 0
        border_color = _get_contrasting_color(cmap_func, morph_val)
        rect = patches.Rectangle(
            (pos[1] - 0.5, pos[0] - 0.5), 1, 1,
            linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle='-'
        )
        ax.add_patch(rect)

    for pos in progenitor_positions:
        morph_val = np.max(norm_data[pos[0], pos[1], :]) / vmax if vmax > 0 else 0
        border_color = _get_contrasting_color(cmap_func, morph_val)
        rect = patches.Rectangle(
            (pos[1] - 0.5, pos[0] - 0.5), 1, 1,
            linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle=':'
        )
        ax.add_patch(rect)


def _add_cell_markers_xz(ax, neuron_positions, progenitor_positions, cmap, norm_data, vmax):
    """Add cell markers to XZ projection."""
    # cmap is already a colormap object, use it directly
    cmap_func = cmap

    for pos in neuron_positions:
        morph_val = np.max(norm_data[pos[0], :, pos[2]]) / vmax if vmax > 0 else 0
        border_color = _get_contrasting_color(cmap_func, morph_val)
        rect = patches.Rectangle(
            (pos[2] - 0.5, pos[0] - 0.5), 1, 1,
            linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle='-'
        )
        ax.add_patch(rect)

    for pos in progenitor_positions:
        morph_val = np.max(norm_data[pos[0], :, pos[2]]) / vmax if vmax > 0 else 0
        border_color = _get_contrasting_color(cmap_func, morph_val)
        rect = patches.Rectangle(
            (pos[2] - 0.5, pos[0] - 0.5), 1, 1,
            linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle=':'
        )
        ax.add_patch(rect)


def _add_cell_markers_yz(ax, neuron_positions, progenitor_positions, cmap, norm_data, vmax):
    """Add cell markers to YZ projection."""
    # cmap is already a colormap object, use it directly
    cmap_func = cmap

    for pos in neuron_positions:
        morph_val = np.max(norm_data[:, pos[1], pos[2]]) / vmax if vmax > 0 else 0
        border_color = _get_contrasting_color(cmap_func, morph_val)
        rect = patches.Rectangle(
            (pos[2] - 0.5, pos[1] - 0.5), 1, 1,
            linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle='-'
        )
        ax.add_patch(rect)

    for pos in progenitor_positions:
        morph_val = np.max(norm_data[:, pos[1], pos[2]]) / vmax if vmax > 0 else 0
        border_color = _get_contrasting_color(cmap_func, morph_val)
        rect = patches.Rectangle(
            (pos[2] - 0.5, pos[1] - 0.5), 1, 1,
            linewidth=1.5, edgecolor=border_color, facecolor='none', linestyle=':'
        )
        ax.add_patch(rect)


def _get_contrasting_color(cmap, value):
    """Get a contrasting border color based on the colormap value."""
    # Get RGB from colormap
    color = cmap(value)[:3]
    # Calculate luminance
    luminance = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    # Return black for light backgrounds, dark gray for dark backgrounds
    return (0.2, 0.2, 0.2) if luminance > 0.5 else (0.8, 0.8, 0.8)


def create_3d_scatter(grid, output_dir, dpi=150, threshold=0.05):
    """
    Create improved 3D scatter plot visualization.

    Uses per-morphogen normalization and better color mixing.
    """
    if not grid.is_3d:
        return None

    num_morphogens = grid.num_morphogens
    colormaps = create_custom_colormaps()

    # Create figure with one 3D subplot per morphogen plus combined
    cols = min(num_morphogens + 1, 4)
    rows = ((num_morphogens + 1) + cols - 1) // cols

    fig = plt.figure(figsize=(5 * cols, 5 * rows))
    fig.suptitle('3D Morphogen Distribution', fontsize=16, fontweight='bold', y=0.98)

    morph_labels = ['Division', 'Differentiation', 'Axon Guidance', 'Connect', 'Weight']

    # Normalize all morphogen data first
    normalized_data = []
    for morph_idx in range(num_morphogens):
        morph_data = grid.get_morphogen_array(morph_idx)
        normalized_data.append(normalize_morphogen_data(morph_data, percentile=98))

    # Individual morphogen plots
    for morph_idx in range(num_morphogens):
        ax = fig.add_subplot(rows, cols, morph_idx + 1, projection='3d')

        norm_data = normalized_data[morph_idx]
        cmap = colormaps[morph_idx % len(colormaps)]

        # Find all points above threshold
        xs, ys, zs, values = [], [], [], []
        for x in range(grid.size_x):
            for y in range(grid.size_y):
                for z in range(grid.size_z):
                    val = norm_data[x, y, z]
                    if val > threshold:
                        xs.append(x)
                        ys.append(y)
                        zs.append(z)
                        values.append(val)

        if xs:
            values = np.array(values)
            # Size based on value with better scaling
            sizes = (values ** 0.7) * 150 + 20

            scatter = ax.scatter(xs, ys, zs, c=values, cmap=cmap,
                                s=sizes, alpha=0.75, edgecolors='none',
                                vmin=0, vmax=1)
            plt.colorbar(scatter, ax=ax, shrink=0.6, label='Concentration')

        ax.set_xlim(0, grid.size_x)
        ax.set_ylim(0, grid.size_y)
        ax.set_zlim(0, grid.size_z)
        ax.set_xlabel('X', fontsize=9)
        ax.set_ylabel('Y', fontsize=9)
        ax.set_zlabel('Z', fontsize=9)
        label = morph_labels[morph_idx] if morph_idx < len(morph_labels) else f'M{morph_idx}'
        ax.set_title(f'M{morph_idx} ({label})', fontsize=11)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=25, azim=45)

    # Combined view with cut-in (removes a quarter to show interior)
    ax_combined = fig.add_subplot(rows, cols, num_morphogens + 1, projection='3d')

    xs, ys, zs, colors_list, sizes_list = [], [], [], [], []

    # Cut-in boundaries: remove the front-right quarter (viewer side)
    # This removes points where x >= half and y >= half (for all z)
    cut_x = grid.size_x // 2  # Start of cut on X axis
    cut_y = grid.size_y // 2  # Start of cut on Y axis

    for x in range(grid.size_x):
        for y in range(grid.size_y):
            for z in range(grid.size_z):
                # Skip points in the cut-in region (front-right quarter)
                if x >= cut_x and y >= cut_y:
                    continue

                # Get all morphogen values at this point
                vals = [normalized_data[i][x, y, z] for i in range(num_morphogens)]
                total = sum(vals)

                if total > threshold:
                    xs.append(x)
                    ys.append(y)
                    zs.append(z)

                    # Create RGB color from first 3 morphogens
                    r = vals[0] if num_morphogens > 0 else 0
                    g = vals[1] if num_morphogens > 1 else 0
                    b = vals[2] if num_morphogens > 2 else 0

                    # Normalize to create visible colors (boost saturation)
                    max_val = max(r, g, b, 0.001)
                    r_norm = r / max_val
                    g_norm = g / max_val
                    b_norm = b / max_val

                    # Set alpha based on total concentration
                    alpha = min(0.9, total * 1.5)

                    colors_list.append((r_norm, g_norm, b_norm, alpha))
                    sizes_list.append((total ** 0.6) * 120 + 15)

    if xs:
        ax_combined.scatter(xs, ys, zs, c=colors_list, s=sizes_list, edgecolors='none')

    # Add cells and connections to combined view
    _add_cells_3d(ax_combined, grid)
    _add_axons_and_connections_3d(ax_combined, grid)

    ax_combined.set_xlim(0, grid.size_x)
    ax_combined.set_ylim(0, grid.size_y)
    ax_combined.set_zlim(0, grid.size_z)
    ax_combined.set_xlabel('X', fontsize=9)
    ax_combined.set_ylabel('Y', fontsize=9)
    ax_combined.set_zlabel('Z', fontsize=9)
    ax_combined.set_title('Combined (RGB) - Cut-in View', fontsize=11)
    ax_combined.set_box_aspect([1, 1, 1])
    ax_combined.view_init(elev=25, azim=45)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = os.path.join(output_dir, 'morphogen_3d_scatter.png')
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    return save_path


def create_combined_display(grid, output_dir, dpi=150):
    """
    Create an improved combined morphogen display with large 3D scatter and morphogen saturation bars.

    Layout similar to 2D morphogen_display:
    - Large combined RGB 3D scatter view on the left
    - Morphogen saturation displays (middle Z slice) on the right with colorbars
    - Grid parameters below
    """
    if not grid.is_3d:
        return None

    num_morphogens = grid.num_morphogens
    colormaps = create_custom_colormaps()

    # Normalize all morphogen data
    normalized_data = []
    for morph_idx in range(num_morphogens):
        morph_data = grid.get_morphogen_array(morph_idx)
        normalized_data.append(normalize_morphogen_data(morph_data, percentile=98))

    # Create figure with layout: [3D plot | morphogen bars] on top, params below
    fig = plt.figure(figsize=(14, 12), facecolor='white')

    # GridSpec: 2 rows (main content, params), main content has 3D plot + morphogen bars
    gs_main = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.15)

    # Sub-gridspec for top row: 3D plot (wider) + morphogen saturation bars
    gs_top = gridspec.GridSpecFromSubplotSpec(1, num_morphogens + 1,
                                               subplot_spec=gs_main[0],
                                               width_ratios=[3] + [0.5] * num_morphogens,
                                               wspace=0.15)

    # Main 3D combined view
    ax_main = fig.add_subplot(gs_top[0], projection='3d')

    threshold = 0.05
    xs, ys, zs, colors_list, sizes_list = [], [], [], [], []

    for x in range(grid.size_x):
        for y in range(grid.size_y):
            for z in range(grid.size_z):
                vals = [normalized_data[i][x, y, z] for i in range(num_morphogens)]
                total = sum(vals)

                if total > threshold:
                    xs.append(x)
                    ys.append(y)
                    zs.append(z)

                    # Create RGB from morphogens
                    r = vals[0] if num_morphogens > 0 else 0
                    g = vals[1] if num_morphogens > 1 else 0
                    b = vals[2] if num_morphogens > 2 else 0

                    max_val = max(r, g, b, 0.001)
                    r_norm = r / max_val
                    g_norm = g / max_val
                    b_norm = b / max_val

                    alpha = min(0.9, total * 1.5)
                    colors_list.append((r_norm, g_norm, b_norm, alpha))
                    sizes_list.append((total ** 0.6) * 120 + 15)

    if xs:
        ax_main.scatter(xs, ys, zs, c=colors_list, s=sizes_list, edgecolors='none')

    # Add cells and connections to 3D plot
    _add_cells_3d(ax_main, grid)
    _add_axons_and_connections_3d(ax_main, grid)

    ax_main.set_xlim(0, grid.size_x)
    ax_main.set_ylim(0, grid.size_y)
    ax_main.set_zlim(0, grid.size_z)
    ax_main.set_xlabel('X', fontsize=12)
    ax_main.set_ylabel('Y', fontsize=12)
    ax_main.set_zlabel('Z', fontsize=12)
    ax_main.set_box_aspect([1, 1, 1])
    ax_main.view_init(elev=25, azim=45)

    # Title with morphogen totals
    totals = [grid.get_morphogen_sum(i) for i in range(num_morphogens)]
    title = f'3D Morphogen Distribution (Step {grid.iteration})\n'
    title += '  '.join([f'M{i}: {t:.2f}' for i, t in enumerate(totals)])
    ax_main.set_title(title, fontsize=14, fontweight='bold')

    # Morphogen saturation bars on the right (middle Z slice like 2D morphogen_display)
    mid_z = grid.size_z // 2
    for m_idx in range(num_morphogens):
        ax_morph = fig.add_subplot(gs_top[m_idx + 1])

        # Get middle Z slice of this morphogen
        slice_data = normalized_data[m_idx][:, :, mid_z]
        cmap = colormaps[m_idx % len(colormaps)]

        img = ax_morph.imshow(slice_data, cmap=cmap, vmin=0, vmax=1,
                              aspect='equal', interpolation='nearest')

        ax_morph.set_title(f'M{m_idx}', fontsize=10)
        ax_morph.axis('off')

        # Add colorbar
        cbar = plt.colorbar(img, ax=ax_morph, shrink=0.8)
        cbar.ax.tick_params(labelsize=8)

    # Parameters text in bottom row
    ax_params = fig.add_subplot(gs_main[1])
    ax_params.axis('off')

    params_text = _format_grid_parameters(grid)
    ax_params.text(0.02, 0.95, params_text, fontfamily='monospace',
                  verticalalignment='top', horizontalalignment='left',
                  transform=ax_params.transAxes, fontsize=10)

    save_path = os.path.join(output_dir, 'morphogen_display.png')
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    return save_path


def _format_grid_parameters(grid):
    """Format grid parameters for display."""
    lines = []

    # Grid info
    dims = f"{grid.size_x}x{grid.size_y}x{grid.size_z}" if grid.is_3d else f"{grid.size_x}x{grid.size_y}"
    lines.append(f"Grid: {dims}  |  Steps: {grid.max_growth_steps}  |  Iteration: {grid.iteration}  |  Morphogens: {grid.num_morphogens}")
    lines.append("")

    # Thresholds
    lines.append("Thresholds:")
    lines.append(f"  Division: {grid.division_threshold:.3f}    Differentiation: {grid.cell_differentiation_threshold:.3f}    Axon Growth: {grid.axon_growth_threshold:.3f}")
    lines.append(f"  Axon Connect: {grid.axon_connect_threshold:.3f}    Max Axon Length: {grid.max_axon_length}")
    lines.append("")

    # Secretion rates
    lines.append("Secretion Rates:")
    prog_rates = " ".join([f"{r:.3f}" for r in grid.progenitor_secretion_rates])
    neur_rates = " ".join([f"{r:.3f}" for r in grid.neuron_secretion_rates])
    lines.append(f"  Progenitor: {prog_rates}")
    lines.append(f"  Neuron:     {neur_rates}")
    lines.append("")

    # Inhibition matrix
    lines.append("Inhibition Matrix:")
    for i, row in enumerate(grid.inhibition_matrix):
        row_str = " ".join([f"{x:.3f}" for x in row])
        lines.append(f"  M{i}: {row_str}")

    return "\n".join(lines)


def create_isosurface_slices(grid, output_dir, dpi=150):
    """
    Create slice views through the 3D volume at different Z levels.

    This provides a cleaner view of the morphogen distribution at each layer.
    """
    if not grid.is_3d:
        return None

    num_morphogens = grid.num_morphogens
    colormaps = create_custom_colormaps()

    # Select representative Z slices
    num_slices = min(5, grid.size_z)
    z_indices = np.linspace(0, grid.size_z - 1, num_slices, dtype=int)

    # Normalize all morphogen data
    normalized_data = []
    for morph_idx in range(num_morphogens):
        morph_data = grid.get_morphogen_array(morph_idx)
        normalized_data.append(normalize_morphogen_data(morph_data, percentile=99))

    # Create figure
    fig, axes = plt.subplots(num_slices, num_morphogens,
                            figsize=(3.5 * num_morphogens, 3 * num_slices))
    if num_morphogens == 1:
        axes = axes.reshape(num_slices, 1)
    if num_slices == 1:
        axes = axes.reshape(1, num_morphogens)

    fig.suptitle('Z-Slice Views of Morphogen Distribution', fontsize=14, fontweight='bold', y=0.98)

    morph_labels = ['Division', 'Diff.', 'Axon', 'Connect', 'Weight']
    neuron_positions, progenitor_positions = get_cell_positions(grid)

    for slice_idx, z in enumerate(z_indices):
        for morph_idx in range(num_morphogens):
            ax = axes[slice_idx, morph_idx]

            slice_data = normalized_data[morph_idx][:, :, z]
            cmap = colormaps[morph_idx % len(colormaps)]

            im = ax.imshow(slice_data, cmap=cmap, vmin=0, vmax=1,
                          aspect='equal', interpolation='nearest')

            # Add cell markers at this Z level
            for pos in neuron_positions:
                if pos[2] == z:
                    rect = patches.Rectangle(
                        (pos[1] - 0.5, pos[0] - 0.5), 1, 1,
                        linewidth=1.5, edgecolor='black', facecolor='none', linestyle='-'
                    )
                    ax.add_patch(rect)

            for pos in progenitor_positions:
                if pos[2] == z:
                    rect = patches.Rectangle(
                        (pos[1] - 0.5, pos[0] - 0.5), 1, 1,
                        linewidth=1.5, edgecolor='gray', facecolor='none', linestyle=':'
                    )
                    ax.add_patch(rect)

            if slice_idx == 0:
                label = morph_labels[morph_idx] if morph_idx < len(morph_labels) else f'M{morph_idx}'
                ax.set_title(f'M{morph_idx} ({label})', fontsize=10)

            if morph_idx == 0:
                ax.set_ylabel(f'Z={z}', fontsize=10)

            ax.set_xticks([])
            ax.set_yticks([])

    # Add colorbar on the right
    fig.subplots_adjust(right=0.92)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='Normalized Concentration')

    plt.tight_layout(rect=[0, 0, 0.92, 0.96])
    save_path = os.path.join(output_dir, 'morphogen_z_slices.png')
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    return save_path


def _add_cells_3d(ax, grid):
    """Add neuron and progenitor cell markers to a 3D plot.

    Draws:
    - Neurons: cyan squares with black border
    - Progenitors: yellow circles with black border
    """
    neuron_positions, progenitor_positions = get_cell_positions(grid)
    for pos in neuron_positions:
        ax.scatter([pos[0]], [pos[1]], [pos[2]], c='cyan', s=100,
                   marker='s', edgecolors='black', linewidths=1.5, alpha=0.9)
    for pos in progenitor_positions:
        ax.scatter([pos[0]], [pos[1]], [pos[2]], c='yellow', s=80,
                   marker='o', edgecolors='black', linewidths=1.5, alpha=0.7)


def _add_axons_and_connections_3d(ax, grid):
    """Add axon paths and neuron connections to a 3D plot.

    Draws:
    - Axon paths: thin gray lines showing the growth path of each neuron's axon
    - Connections: thicker colored lines between connected neurons (source -> target)
      Line color indicates connection weight (darker = stronger)
    """
    # Draw axon paths (the growth trajectory, not necessarily connected)
    for cell_id in grid.get_neuron_ids():
        axon = grid.get_axon(cell_id)
        if axon and len(axon) > 1:
            # Extract x, y, z coordinates from axon path
            axon_x = [pos[0] for pos in axon]
            axon_y = [pos[1] for pos in axon]
            axon_z = [pos[2] for pos in axon]
            ax.plot(axon_x, axon_y, axon_z, c='gray', linewidth=0.8, alpha=0.4)

    # Draw actual neuron connections (from connection matrix)
    source_indices, target_indices = grid.neuron_connections.nonzero()
    if len(source_indices) > 0:
        weights = grid.neuron_connections[source_indices, target_indices].toarray().flatten()
        max_weight = weights.max() if weights.max() > 0 else 1.0

        for i in range(len(source_indices)):
            source_id = source_indices[i] + 1  # Convert back to 1-indexed cell ID
            target_id = target_indices[i] + 1

            source_pos = grid.get_cell_position(source_id)
            target_pos = grid.get_cell_position(target_id)

            if source_pos is None or target_pos is None:
                continue

            # Normalize weight for color intensity
            weight = weights[i]
            intensity = weight / max_weight

            # Color: from light magenta (weak) to dark magenta (strong)
            color = (0.8 * intensity + 0.2, 0.1, 0.8 * intensity + 0.2)
            linewidth = 1.0 + 2.0 * intensity

            ax.plot([source_pos[0], target_pos[0]],
                    [source_pos[1], target_pos[1]],
                    [source_pos[2], target_pos[2]],
                    c=color, linewidth=linewidth, alpha=0.7)


def create_spinning_animation(grid, output_dir, dpi=100, fps=5, duration=8.0):
    """
    Create a spinning GIF animation of the 3D morphogen distribution.

    Layout matches create_combined_display:
    - 3D scatter view on left (spins)
    - Morphogen saturation bars on right (static)
    - Parameters below (static)

    Args:
        grid: Grid object with morphogen data
        output_dir: Directory to save the GIF
        dpi: Output DPI (lower for smaller file size)
        fps: Frames per second (default 5 for slower animation)
        duration: Duration of one full rotation in seconds (default 8 for slower)

    Returns:
        Path to saved GIF file
    """
    if not grid.is_3d:
        return None

    num_morphogens = grid.num_morphogens
    colormaps = create_custom_colormaps()

    # Normalize all morphogen data
    normalized_data = []
    for morph_idx in range(num_morphogens):
        morph_data = grid.get_morphogen_array(morph_idx)
        normalized_data.append(normalize_morphogen_data(morph_data, percentile=98))

    # Build scatter data
    threshold = 0.05
    xs, ys, zs, colors_list, sizes_list = [], [], [], [], []

    for x in range(grid.size_x):
        for y in range(grid.size_y):
            for z in range(grid.size_z):
                vals = [normalized_data[i][x, y, z] for i in range(num_morphogens)]
                total = sum(vals)

                if total > threshold:
                    xs.append(x)
                    ys.append(y)
                    zs.append(z)

                    # Create RGB color from first 3 morphogens
                    r = vals[0] if num_morphogens > 0 else 0
                    g = vals[1] if num_morphogens > 1 else 0
                    b = vals[2] if num_morphogens > 2 else 0

                    max_val = max(r, g, b, 0.001)
                    r_norm = r / max_val
                    g_norm = g / max_val
                    b_norm = b / max_val

                    alpha = min(0.9, total * 1.5)
                    colors_list.append((r_norm, g_norm, b_norm, alpha))
                    sizes_list.append((total ** 0.6) * 120 + 15)

    if not xs:
        print("  No data points above threshold for animation")
        return None

    # Create figure with layout matching combined_display_improved
    fig = plt.figure(figsize=(14, 12), facecolor='white')

    # GridSpec: 2 rows (main content, params), main content has 3D plot + morphogen bars
    gs_main = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.15)

    # Sub-gridspec for top row: 3D plot (wider) + morphogen saturation bars
    gs_top = gridspec.GridSpecFromSubplotSpec(1, num_morphogens + 1,
                                               subplot_spec=gs_main[0],
                                               width_ratios=[3] + [0.5] * num_morphogens,
                                               wspace=0.15)

    # Main 3D combined view (this rotates)
    ax_main = fig.add_subplot(gs_top[0], projection='3d')

    # Initial scatter plot
    scatter = ax_main.scatter(xs, ys, zs, c=colors_list, s=sizes_list, edgecolors='none')

    # Add cells and connections
    _add_cells_3d(ax_main, grid)
    _add_axons_and_connections_3d(ax_main, grid)

    ax_main.set_xlim(0, grid.size_x)
    ax_main.set_ylim(0, grid.size_y)
    ax_main.set_zlim(0, grid.size_z)
    ax_main.set_xlabel('X', fontsize=12)
    ax_main.set_ylabel('Y', fontsize=12)
    ax_main.set_zlabel('Z', fontsize=12)
    ax_main.set_box_aspect([1, 1, 1])

    # Title with morphogen totals
    totals = [grid.get_morphogen_sum(i) for i in range(num_morphogens)]
    title = f'3D Morphogen Distribution (Step {grid.iteration})\n'
    title += '  '.join([f'M{i}: {t:.2f}' for i, t in enumerate(totals)])
    ax_main.set_title(title, fontsize=14, fontweight='bold')

    # Morphogen saturation bars on the right (static, middle Z slice)
    mid_z = grid.size_z // 2
    for m_idx in range(num_morphogens):
        ax_morph = fig.add_subplot(gs_top[m_idx + 1])

        # Get middle Z slice of this morphogen
        slice_data = normalized_data[m_idx][:, :, mid_z]
        cmap = colormaps[m_idx % len(colormaps)]

        img = ax_morph.imshow(slice_data, cmap=cmap, vmin=0, vmax=1,
                              aspect='equal', interpolation='nearest')

        ax_morph.set_title(f'M{m_idx}', fontsize=10)
        ax_morph.axis('off')

        # Add colorbar
        cbar = plt.colorbar(img, ax=ax_morph, shrink=0.8)
        cbar.ax.tick_params(labelsize=8)

    # Parameters text in bottom row (static)
    ax_params = fig.add_subplot(gs_main[1])
    ax_params.axis('off')

    params_text = _format_grid_parameters(grid)
    ax_params.text(0.02, 0.95, params_text, fontfamily='monospace',
                  verticalalignment='top', horizontalalignment='left',
                  transform=ax_params.transAxes, fontsize=10)

    # Calculate frames for slower animation
    num_frames = int(fps * duration)
    angle_step = 360 / num_frames

    def update(frame):
        ax_main.view_init(elev=25, azim=frame * angle_step)
        return scatter,

    # Create animation
    anim = FuncAnimation(fig, update, frames=num_frames, interval=1000/fps, blit=False)

    # Save as GIF
    save_path = os.path.join(output_dir, 'morphogen_3d_spinning.gif')
    writer = PillowWriter(fps=fps)
    anim.save(save_path, writer=writer, dpi=dpi)
    plt.close(fig)

    return save_path


def visualize_genome(genome_path, output_dir=None, dpi=150):
    """
    Generate all improved visualizations for a genome.

    Args:
        genome_path: Path to best_genome.json
        output_dir: Directory to save outputs (default: same as genome)
        dpi: Output image DPI
    """
    # Load genome
    print(f"Loading genome from: {genome_path}")
    genome = Genome.from_json(filepath=genome_path)

    # Determine output directory
    if output_dir is None:
        output_dir = os.path.dirname(genome_path)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Output directory: {output_dir}")

    # Run simulation
    print("Running simulation...")
    grid = run_simulation_to_end(genome)

    print(f"Grid dimensions: {grid.size_x}x{grid.size_y}x{grid.size_z}")
    print(f"Is 3D: {grid.is_3d}")
    print(f"Morphogens: {grid.num_morphogens}")
    print(f"Final iteration: {grid.iteration}")

    if not grid.is_3d:
        print("Grid is 2D - these visualizations are designed for 3D grids")
        print("Use the standard morphogen_display for 2D grids")
        return

    # Generate visualizations
    print("\nGenerating RGB projections (combined morphogens)...")
    proj_path = create_rgb_projections(grid, output_dir, dpi)
    if proj_path:
        print(f"  Saved: {proj_path}")

    print("Generating 3D scatter plots...")
    scatter_path = create_3d_scatter(grid, output_dir, dpi)
    if scatter_path:
        print(f"  Saved: {scatter_path}")

    print("Generating combined display...")
    combined_path = create_combined_display(grid, output_dir, dpi)
    if combined_path:
        print(f"  Saved: {combined_path}")

    print("Generating spinning animation (GIF)...")
    anim_path = create_spinning_animation(grid, output_dir, dpi=100)
    if anim_path:
        print(f"  Saved: {anim_path}")

    print("\nVisualization complete!")


def main():
    parser = argparse.ArgumentParser(
        description='Enhanced 3D Genome Visualization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize a single 3D genome
  python visualize_3d_genome.py experiments/_Exp2Dvs3D/results/K01_3D_R01/best_genome.json

  # Specify output directory
  python visualize_3d_genome.py best_genome.json --output-dir ./visualizations

  # High resolution output
  python visualize_3d_genome.py best_genome.json --dpi 300
        """
    )

    parser.add_argument('genome_path', help='Path to best_genome.json file')
    parser.add_argument('--output-dir', '-o', help='Output directory (default: same as genome)')
    parser.add_argument('--dpi', type=int, default=150, help='Output DPI (default: 150)')

    args = parser.parse_args()

    if not os.path.exists(args.genome_path):
        print(f"Error: File not found: {args.genome_path}")
        sys.exit(1)

    visualize_genome(args.genome_path, args.output_dir, args.dpi)


if __name__ == "__main__":
    main()
