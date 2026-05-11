#!/usr/bin/env python3
"""
3D Neural Development Visualization using Manim (manimgl).

Creates an animated visualization showing:
- Morphogen gradients as RGB-colored points (like visualize_3d_genome.py)
- Neurons as cubes with colored borders
- Gradual morphogen diffusion over simulation steps
- Slow camera rotation

Usage:
    manimgl test_viz_3d_manim.py MorphogenDevelopment3D -w
    manimgl test_viz_3d_manim.py MorphogenDevelopment3D -w --hd
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
import tempfile

# Try importing manimlib (manimgl)
try:
    from manimlib import *
except ImportError:
    print("Error: manimlib (manimgl) not found. Install with: pip install manimgl")
    sys.exit(1)

# Add src directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from genome import Genome
from grid import Grid


def load_genome_from_file(genome_path):
    """Load a genome from a JSON file."""
    if os.path.exists(genome_path):
        return Genome.from_json(filepath=genome_path)
    return None


def create_default_3d_genome():
    """Create a default 3D genome for visualization."""
    size = 10
    num_morphogens = 4  # Need 4 for create_mock_grid_with_data

    # Higher secretion rates for faster visible morphogen buildup
    progenitor_secretion_rates = np.array([1.0, 0.8, 0.6, 0.5])
    neuron_secretion_rates = np.array([0.4, 0.8, 1.0, 0.7])

    inhibition_matrix = np.array([
        [0.1, 0.05, 0.0, 0.0],
        [0.05, 0.1, 0.05, 0.0],
        [0.0, 0.05, 0.1, 0.05],
        [0.0, 0.0, 0.05, 0.1],
    ])

    def create_diffusion_pattern():
        pattern = np.ones((3, 3, 3)) / 27
        pattern[1, 1, 1] = 0.12
        return pattern / pattern.sum()

    diffusion_patterns = [create_diffusion_pattern() for _ in range(num_morphogens)]

    return Genome(
        max_growth_steps=200,
        size_x=size,
        size_y=size,
        size_z=size,
        diffusion_rate=0.25,  # Higher diffusion for faster spread
        num_morphogens=num_morphogens,
        division_threshold=0.35,
        cell_differentiation_threshold=0.45,
        axon_growth_threshold=0.3,
        max_axon_length=5,
        axon_connect_threshold=0.4,
        self_connect_isolated_neurons_fraction=0.5,
        weight_adjustment_target=0.5,
        weight_adjustment_rate=0.03,
        progenitor_secretion_rates=progenitor_secretion_rates,
        neuron_secretion_rates=neuron_secretion_rates,
        inhibition_matrix=inhibition_matrix,
        diffusion_patterns=diffusion_patterns,
    )


def normalize_morphogen_data(data, percentile=98):
    """Normalize morphogen data using percentile-based scaling."""
    if data.max() == 0:
        return data
    vmax = np.percentile(data, percentile)
    if vmax == 0:
        vmax = data.max()
    return np.clip(data / vmax, 0, 1)


class MorphogenDevelopment3D(ThreeDScene):
    """
    3D visualization of neural development with morphogen gradients.

    Shows morphogen concentrations as RGB-colored scatter points and
    neurons/progenitors as cubes with colored borders.
    """

    CONFIG = {
        "camera_config": {
            "background_color": "#1a1a2e",
        },
        "simulation_steps": 200,  # Longer animation for full camera rotation
        "steps_per_frame": 2,     # Slower progression
        "morphogen_threshold": 0.08,  # Higher threshold to show fewer points
        "genome_path": None,
    }

    def construct(self):
        # Load or create genome
        genome = None
        if self.CONFIG["genome_path"]:
            genome = load_genome_from_file(self.CONFIG["genome_path"])

        if genome is None:
            genome = create_default_3d_genome()

        # Import helper to create populated grid
        from test_viz_3d import create_mock_grid_with_data

        # Create grid with mock data (cells and morphogens already populated)
        self.grid = create_mock_grid_with_data(genome, target_neurons=15, target_edges=20)

        # Run a few simulation steps to let things evolve
        initial_steps = 3  # Fewer steps to preserve visible morphogen gradients
        print(f"Running {initial_steps} simulation steps...")
        for _ in range(initial_steps):
            if self.grid.iteration < self.grid.max_growth_steps:
                self.grid.step()

        # Debug: check state after initial steps
        print(f"After initial steps: iteration={self.grid.iteration}")
        for m_idx in range(self.grid.num_morphogens):
            morph_sum = self.grid.get_morphogen_sum(m_idx)
            print(f"  M{m_idx} total: {morph_sum:.4f}")

        # Calculate scale and offset for centering
        center = np.array([self.grid.size_x / 2, self.grid.size_y / 2, self.grid.size_z / 2])
        self.scale = 0.4  # Slightly smaller to fit better
        self.offset = -center * self.scale

        # Setup camera - center at origin, appropriate distance
        frame = self.camera.frame
        frame.set_euler_angles(theta=-30 * DEGREES, phi=65 * DEGREES)
        frame.move_to(ORIGIN)  # Center at origin where grid is
        frame.set_height(8)  # Control zoom level

        # Add lighting for better 3D depth perception
        self.camera.light_source.move_to(3*OUT + 2*UP + 2*RIGHT)

        # Create bounding box
        self.create_bounding_box(self.grid, self.scale, self.offset)

        # Create axes labels
        self.create_axes_labels(self.grid, self.scale, self.offset)

        # Initial title
        title = Text("3D Neural Development", font_size=36, color=WHITE)
        title.to_edge(UP)
        title.fix_in_frame()
        self.add(title)

        # Morphogen legend
        legend = self.create_morphogen_legend()
        legend.fix_in_frame()
        self.add(legend)

        # Create morphogen pool (pre-allocated spheres for smooth updates)
        max_dots = self.grid.size_x * self.grid.size_y * self.grid.size_z
        morphogen_group = self.create_morphogen_pool(max_dots)
        self.add(morphogen_group)

        # Initialize frame counter for dynamic saturation
        self.current_frame = 0

        # Initial morphogen update
        self.update_morphogen_pool()
        print(f"Created morphogen pool with {len(self.morphogen_pool)} dots")

        # Create projection panels (colored 2D projections like matplotlib)
        self.create_projection_panels()

        # Cell storage and target positions for smooth movement
        cell_objects = {}
        self.cell_targets = {}  # Store target positions for smooth interpolation
        self.update_cell_visualization(self.grid, cell_objects, self.scale, self.offset)

        # Initial step counter
        self.step_text = Text(f"Step: {self.grid.iteration}", font_size=24, color=WHITE)
        self.step_text.to_edge(DOWN + RIGHT)
        self.step_text.fix_in_frame()
        self.add(self.step_text)

        # Start slow camera rotation
        def rotate_camera(mob, dt):
            mob.increment_theta(0.15 * dt)

        frame.add_updater(rotate_camera)

        self.wait(0.5)

        # Setup morphogen injection points to maintain distinct colored clouds
        # These sources continuously inject morphogens to prevent blending into one color
        self.setup_morphogen_sources()

        # Run simulation steps
        total_steps = self.CONFIG["simulation_steps"]
        while self.current_frame < total_steps:
            # Run simulation step (diffusion, etc.)
            if self.grid.iteration < self.grid.max_growth_steps:
                self.grid.step()

            # Inject morphogens at source points to maintain distinct colored clouds
            self.inject_morphogens(self.current_frame)

            # Migrate neurons toward RED (M0) morphogen
            self.migrate_neurons(cell_objects)

            # Update visualizations
            self.update_morphogen_pool()
            self.update_cell_visualization(self.grid, cell_objects, self.scale, self.offset)

            # Update projection panels (every 5 frames for performance)
            if self.current_frame % 5 == 0:
                self.update_projection_panels()

            # Update frame counter
            self.current_frame += 1
            self.remove(self.step_text)
            self.step_text = Text(f"Frame: {self.current_frame}", font_size=24, color=WHITE)
            self.step_text.to_edge(DOWN + RIGHT)
            self.step_text.fix_in_frame()
            self.add(self.step_text)

            # Wait for frame visibility
            self.wait(0.2)

        # Final rotation to complete full 360 degrees
        self.wait(5.0)

        # Remove camera rotation
        frame.remove_updater(rotate_camera)

    def create_morphogen_pool(self, max_dots=1200):
        """Create a fixed pool of reusable Sphere objects for morphogen visualization."""
        self.morphogen_pool = []
        self.morphogen_base_radius = 0.06  # Store base radius for M0 scaling
        for _ in range(max_dots):
            # Higher resolution spheres for smoother appearance
            dot = Sphere(radius=self.morphogen_base_radius, resolution=(8, 8), color=WHITE)
            dot.set_opacity(0)  # Start invisible
            dot.set_gloss(0.15)  # Subtle gloss for depth perception
            self.morphogen_pool.append(dot)
        return Group(*self.morphogen_pool)

    def update_morphogen_pool(self):
        """Update pool positions, colors, and visibility based on current morphogen state."""
        threshold = self.CONFIG["morphogen_threshold"]

        # Fixed saturation boost for vivid colors
        saturation_boost = 0.6

        # Normalize morphogen data
        normalized_data = []
        for m_idx in range(min(3, self.grid.num_morphogens)):
            morph_data = self.grid.get_morphogen_array(m_idx)
            normalized_data.append(normalize_morphogen_data(morph_data, percentile=98))

        dot_idx = 0
        visible_count = 0

        for x in range(self.grid.size_x):
            for y in range(self.grid.size_y):
                for z in range(self.grid.size_z):
                    if dot_idx >= len(self.morphogen_pool):
                        break

                    # Get morphogen values for RGB
                    vals = [normalized_data[i][x, y, z] if i < len(normalized_data) else 0
                            for i in range(3)]
                    total = sum(vals)
                    dot = self.morphogen_pool[dot_idx]

                    if total > threshold:
                        # Position
                        pos = np.array([x, y, z]) * self.scale + self.offset
                        dot.move_to(pos)

                        # Beautiful RGB blending with enhanced saturation
                        # Use power curve to emphasize dominant colors while allowing smooth blends
                        r = vals[0] ** 0.7  # Power < 1 spreads values, keeps color vivid
                        g = vals[1] ** 0.7
                        b = vals[2] ** 0.7

                        # Normalize to maintain brightness
                        max_channel = max(r, g, b, 0.001)
                        r = r / max_channel
                        g = g / max_channel
                        b = b / max_channel

                        # Boost saturation - push toward dominant color (dynamic!)
                        # This prevents muddy brown by making non-dominant channels dimmer
                        avg = (r + g + b) / 3
                        r = avg + (r - avg) * (1 + saturation_boost)
                        g = avg + (g - avg) * (1 + saturation_boost)
                        b = avg + (b - avg) * (1 + saturation_boost)

                        # M0 (RED) prominence - neurons follow this morphogen
                        m0_dominance = vals[0] / max(total, 0.001)
                        if m0_dominance > 0.5:
                            # M0-dominant points get brightness boost
                            r = min(1.0, r * 1.2)

                        # Clamp to valid range
                        r = max(0, min(1, r))
                        g = max(0, min(1, g))
                        b = max(0, min(1, b))

                        color = rgb_to_color([r, g, b])
                        dot.set_color(color)

                        # Opacity based on total concentration
                        # M0-dominant points get higher opacity
                        if m0_dominance > 0.5:
                            opacity = min(0.6, total * 0.6)
                        else:
                            opacity = min(0.45, total * 0.5)

                        dot.set_opacity(opacity)
                        visible_count += 1
                    else:
                        # Hide dots below threshold
                        dot.set_opacity(0)

                    dot_idx += 1

        # Hide any remaining unused dots
        for i in range(dot_idx, len(self.morphogen_pool)):
            self.morphogen_pool[i].set_opacity(0)

        print(f"  Morphogen visible: {visible_count}/{dot_idx}")

    def setup_morphogen_sources(self):
        """Setup moving source points that inject distinct morphogens."""
        # Create source points at different starting positions
        # Each source emits one specific morphogen color
        size = self.grid.size_x
        self.morphogen_sources = [
            # M0 (Red) - starts bottom-left, moves diagonally
            {"morphogen": 0, "pos": np.array([1.0, 1.0, 1.0]), "velocity": np.array([0.15, 0.12, 0.08])},
            # M1 (Green) - starts top-right, moves opposite
            {"morphogen": 1, "pos": np.array([size-2, size-2, 1.0]), "velocity": np.array([-0.12, -0.1, 0.1])},
            # M2 (Blue) - starts center-top, moves downward
            {"morphogen": 2, "pos": np.array([size/2, 1.0, size-2]), "velocity": np.array([0.08, 0.15, -0.12])},
        ]

    def inject_morphogens(self, frame):
        """Inject morphogens at moving source points to create distinct colored clouds."""
        size = self.grid.size_x
        injection_strength = 0.8  # How much morphogen to inject
        injection_radius = 2.5    # Radius of injection area

        for source in self.morphogen_sources:
            # Update source position (bounce off walls)
            source["pos"] += source["velocity"]
            for i in range(3):
                if source["pos"][i] < 1 or source["pos"][i] > size - 2:
                    source["velocity"][i] *= -1
                    source["pos"][i] = np.clip(source["pos"][i], 1, size - 2)

            # Inject morphogen in a sphere around the source point
            cx, cy, cz = source["pos"]
            m_idx = source["morphogen"]
            morph_array = self.grid.get_morphogen_array(m_idx)

            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    for dz in range(-3, 4):
                        x = int(cx + dx)
                        y = int(cy + dy)
                        z = int(cz + dz)

                        if 0 <= x < size and 0 <= y < size and 0 <= z < size:
                            dist = np.sqrt(dx*dx + dy*dy + dz*dz)
                            if dist < injection_radius:
                                # Gaussian-like falloff from center
                                strength = injection_strength * np.exp(-dist * dist / 3.0)
                                morph_array[x, y, z] += strength

        # Apply gentle decay to prevent unbounded accumulation
        for m_idx in range(min(3, self.grid.num_morphogens)):
            morph_array = self.grid.get_morphogen_array(m_idx)
            morph_array *= 0.95  # 5% decay per step

    def create_projection_image(self, projection_type='xy'):
        """Create a colored projection image from morphogen data.

        Args:
            projection_type: 'xy' (top), 'xz' (front), or 'yz' (side)

        Returns:
            PIL Image with RGB morphogen coloring
        """
        # Get morphogen data for first 3 morphogens (RGB)
        m0 = normalize_morphogen_data(self.grid.get_morphogen_array(0), percentile=98)
        m1 = normalize_morphogen_data(self.grid.get_morphogen_array(1), percentile=98) if self.grid.num_morphogens > 1 else np.zeros_like(m0)
        m2 = normalize_morphogen_data(self.grid.get_morphogen_array(2), percentile=98) if self.grid.num_morphogens > 2 else np.zeros_like(m0)

        # Create projection by averaging along appropriate axis
        if projection_type == 'xy':
            r = np.mean(m0, axis=2)  # Average over Z
            g = np.mean(m1, axis=2)
            b = np.mean(m2, axis=2)
        elif projection_type == 'xz':
            r = np.mean(m0, axis=1)  # Average over Y
            g = np.mean(m1, axis=1)
            b = np.mean(m2, axis=1)
        else:  # yz
            r = np.mean(m0, axis=0)  # Average over X
            g = np.mean(m1, axis=0)
            b = np.mean(m2, axis=0)

        # Boost colors for visibility
        r = np.clip(r * 2.0, 0, 1)
        g = np.clip(g * 2.0, 0, 1)
        b = np.clip(b * 2.0, 0, 1)

        # Add cell markers
        neuron_positions = [self.grid.get_cell_position(cid) for cid in self.grid.get_neuron_ids()]
        progenitor_positions = [self.grid.get_cell_position(cid) for cid in self.grid.get_cell_ids()
                                if not self.grid.is_neuron(cid)]

        # Create RGB image
        height, width = r.shape
        img_array = np.zeros((height, width, 3), dtype=np.uint8)

        # Fill with morphogen colors (scale to 0-255)
        img_array[:, :, 0] = (r * 255).astype(np.uint8)
        img_array[:, :, 1] = (g * 255).astype(np.uint8)
        img_array[:, :, 2] = (b * 255).astype(np.uint8)

        # Add cell markers as bright spots
        for pos in neuron_positions:
            if pos is None:
                continue
            if projection_type == 'xy':
                px, py = int(pos[0]), int(pos[1])
            elif projection_type == 'xz':
                px, py = int(pos[0]), int(pos[2])
            else:
                px, py = int(pos[1]), int(pos[2])

            if 0 <= px < height and 0 <= py < width:
                # Cyan marker for neurons
                img_array[px, py] = [0, 255, 255]

        for pos in progenitor_positions:
            if pos is None:
                continue
            if projection_type == 'xy':
                px, py = int(pos[0]), int(pos[1])
            elif projection_type == 'xz':
                px, py = int(pos[0]), int(pos[2])
            else:
                px, py = int(pos[1]), int(pos[2])

            if 0 <= px < height and 0 <= py < width:
                # Yellow marker for progenitors
                img_array[px, py] = [255, 255, 0]

        # Create PIL image and scale up for visibility
        img = Image.fromarray(img_array)
        scale_factor = 8  # Scale up for better visibility
        img = img.resize((width * scale_factor, height * scale_factor), Image.NEAREST)

        return img

    def create_projection_panels(self):
        """Create projection panels as ImageMobjects in a column on the left."""
        self.projection_dir = tempfile.mkdtemp()
        self.projection_types = ['xy', 'xz', 'yz']  # Top, front, and side views

        self.projection_mobjects = {}
        self.projection_labels = {}
        self.projection_borders = {}

        # Stack vertically on the left side
        positions = {
            'xy': np.array([-5.5, 2.0, 0]),   # Top-left
            'xz': np.array([-5.5, 0.0, 0]),   # Middle-left
            'yz': np.array([-5.5, -2.0, 0]),  # Bottom-left
        }

        labels = {
            'xy': 'XY (Top)',
            'xz': 'XZ (Front)',
            'yz': 'YZ (Side)',
        }

        for proj_type in self.projection_types:
            # Create initial image
            img = self.create_projection_image(proj_type)
            img_path = os.path.join(self.projection_dir, f'proj_{proj_type}.png')
            img.save(img_path)

            # Create ImageMobject (smaller to fit 3 in column)
            img_mob = ImageMobject(img_path)
            img_mob.set_height(1.6)
            img_mob.move_to(positions[proj_type])
            img_mob.fix_in_frame()

            # Create border
            border = Rectangle(
                width=img_mob.get_width() + 0.1,
                height=img_mob.get_height() + 0.1,
                stroke_color="#666688",
                stroke_width=2,
                fill_opacity=0
            )
            border.move_to(positions[proj_type])
            border.fix_in_frame()

            # Create label
            label = Text(labels[proj_type], font_size=14, color=WHITE)
            label.next_to(border, UP, buff=0.05)
            label.fix_in_frame()

            self.projection_mobjects[proj_type] = img_mob
            self.projection_borders[proj_type] = border
            self.projection_labels[proj_type] = label

            self.add(border)
            self.add(img_mob)
            self.add(label)

    def update_projection_panels(self):
        """Update projection images with current morphogen state."""
        for proj_type in self.projection_types:
            # Create new image with unique filename to avoid caching
            img = self.create_projection_image(proj_type)
            img_path = os.path.join(self.projection_dir, f'proj_{proj_type}_{self.current_frame}.png')
            img.save(img_path)

            # Get current position before removing
            old_mob = self.projection_mobjects[proj_type]
            pos = old_mob.get_center()

            # Remove old and create new
            self.remove(old_mob)

            new_mob = ImageMobject(img_path)
            new_mob.set_height(1.6)
            new_mob.move_to(pos)
            new_mob.fix_in_frame()

            self.projection_mobjects[proj_type] = new_mob
            self.add(new_mob)

            # Clean up old image file to avoid disk bloat
            old_path = os.path.join(self.projection_dir, f'proj_{proj_type}_{self.current_frame - 5}.png')
            if os.path.exists(old_path):
                try:
                    os.remove(old_path)
                except OSError:
                    pass

    def migrate_neurons(self, cell_objects):
        """Move neurons toward RED (M0) morphogen concentration peaks."""
        import random

        # Initialize momentum tracking if not exists
        if not hasattr(self, 'neuron_momentum'):
            self.neuron_momentum = {}

        # Get M0 (RED) morphogen array - this is what neurons follow!
        m0_array = self.grid.get_morphogen_array(0)

        neuron_ids = list(self.grid.get_neuron_ids())
        random.shuffle(neuron_ids)

        migrations = 0
        for nid in neuron_ids:
            pos = self.grid.get_cell_position(nid)
            if not pos:
                continue

            neighbors = self.grid.get_neighbors(pos)
            if not neighbors:
                continue

            # Initialize momentum for this neuron if needed
            if nid not in self.neuron_momentum:
                self.neuron_momentum[nid] = np.array([0.0, 0.0, 0.0])

            # Calculate gradient direction from RED (M0) morphogen field
            current_m0 = m0_array[pos]
            gradient = np.array([0.0, 0.0, 0.0])

            empty_neighbors = []
            for neighbor in neighbors:
                # Check if position is empty
                if self.grid._neurons[neighbor] != 0 or self.grid._progenitors[neighbor] != 0:
                    continue
                empty_neighbors.append(neighbor)

                # Calculate gradient contribution from RED morphogen
                neighbor_m0 = m0_array[neighbor]
                direction = np.array(neighbor) - np.array(pos)
                gradient += direction * (neighbor_m0 - current_m0)

            if not empty_neighbors:
                continue

            # Update momentum with gradient (creates consistent drift toward red)
            momentum_decay = 0.85
            gradient_strength = 3.0  # Stronger pull toward red concentration
            self.neuron_momentum[nid] = (
                self.neuron_momentum[nid] * momentum_decay +
                gradient * gradient_strength
            )

            # Find best neighbor considering both gradient and momentum
            best_neighbor = None
            best_score = -float('inf')

            for neighbor in empty_neighbors:
                direction = np.array(neighbor) - np.array(pos)
                # Score based on alignment with momentum + RED morphogen value
                momentum_score = np.dot(direction, self.neuron_momentum[nid])
                morphogen_score = m0_array[neighbor]  # Follow RED!
                total_score = momentum_score * 0.4 + morphogen_score * 0.6

                if total_score > best_score:
                    best_score = total_score
                    best_neighbor = neighbor

            # Migration probability (60%) for visible but not constant movement
            if best_neighbor and random.random() < 0.6:
                # Move neuron in grid data structures
                self.grid._neurons[pos] = 0
                self.grid._neurons[best_neighbor] = nid
                self.grid._cell_positions[nid] = best_neighbor
                migrations += 1

        if migrations > 0:
            print(f"  Migrated {migrations} neurons toward RED")

    def update_cell_visualization(self, grid, cell_objects, scale, offset):
        """Update cell visualization with smooth movement interpolation."""
        current_cell_ids = set(grid.get_cell_ids())
        neuron_count = len(list(grid.get_neuron_ids()))
        progenitor_count = len(current_cell_ids) - neuron_count
        print(f"  Cells: {len(current_cell_ids)} (neurons: {neuron_count}, progenitors: {progenitor_count})")

        # Remove cells that no longer exist
        for cell_id in list(cell_objects.keys()):
            if cell_id not in current_cell_ids:
                cell_objects[cell_id].clear_updaters()
                self.remove(cell_objects[cell_id])
                del cell_objects[cell_id]
                if cell_id in self.cell_targets:
                    del self.cell_targets[cell_id]

        # Add or update cells with smooth movement
        for cell_id in current_cell_ids:
            pos = grid.get_cell_position(cell_id)
            if pos is None:
                continue

            manim_pos = np.array(pos, dtype=float) * scale + offset

            if cell_id in cell_objects:
                # Update target position for smooth interpolation
                self.cell_targets[cell_id] = manim_pos
            else:
                # Create new cell - similar size to morphogen dots but distinguishable
                if grid.is_neuron(cell_id):
                    # Neurons: bright cyan/teal sphere, similar size to morphogen dots
                    cell_mob = Sphere(radius=0.08, resolution=(12, 12))
                    cell_mob.set_color(interpolate_color(BLUE, "#76EEC6", 0.5))
                    cell_mob.set_opacity(1.0)  # Fully opaque to stand out
                    cell_mob.set_gloss(0.6)
                else:
                    # Progenitors: yellow/orange sphere
                    cell_mob = Sphere(radius=0.07, resolution=(10, 10))
                    cell_mob.set_color(interpolate_color(YELLOW, ORANGE, 0.3))
                    cell_mob.set_opacity(0.9)
                    cell_mob.set_gloss(0.3)

                cell_mob.move_to(manim_pos)
                cell_objects[cell_id] = cell_mob
                self.cell_targets[cell_id] = manim_pos

                # Add updater for smooth movement toward target
                def make_updater(cid):
                    def smooth_move(mob, dt):
                        if cid in self.cell_targets:
                            target = self.cell_targets[cid]
                            current = mob.get_center()
                            # Smooth interpolation (ease toward target)
                            lerp_factor = min(1.0, dt * 5.0)  # Adjust speed here
                            new_pos = current + (target - current) * lerp_factor
                            mob.move_to(new_pos)
                    return smooth_move

                cell_mob.add_updater(make_updater(cell_id))
                self.add(cell_mob)

    def create_bounding_box(self, grid, scale, offset):
        """Create a wireframe bounding box for the grid."""
        corners = [
            np.array([0, 0, 0]),
            np.array([grid.size_x, 0, 0]),
            np.array([grid.size_x, grid.size_y, 0]),
            np.array([0, grid.size_y, 0]),
            np.array([0, 0, grid.size_z]),
            np.array([grid.size_x, 0, grid.size_z]),
            np.array([grid.size_x, grid.size_y, grid.size_z]),
            np.array([0, grid.size_y, grid.size_z])
        ]

        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]

        box_color = "#555555"
        for start_idx, end_idx in edges:
            start = corners[start_idx] * scale + offset
            end = corners[end_idx] * scale + offset
            line = Line3D(start, end, color=box_color, width=0.02)
            line.set_opacity(0.4)
            self.add(line)

    def create_axes_labels(self, grid, scale, offset):
        """Create axis labels."""
        axis_length = max(grid.size_x, grid.size_y, grid.size_z) * scale * 0.6

        # X axis
        x_line = Line3D(offset, offset + np.array([axis_length, 0, 0]), color=RED, width=0.03)
        self.add(x_line)

        # Y axis
        y_line = Line3D(offset, offset + np.array([0, axis_length, 0]), color=GREEN, width=0.03)
        self.add(y_line)

        # Z axis
        z_line = Line3D(offset, offset + np.array([0, 0, axis_length]), color=BLUE, width=0.03)
        self.add(z_line)

    def create_morphogen_legend(self):
        """Create a legend for morphogen colors."""
        legend = VGroup()

        items = [
            ("M0 (Red) - Neurons follow", RED),
            ("M1 (Green)", GREEN),
            ("M2 (Blue)", BLUE),
            ("Neuron", interpolate_color(BLUE, "#76EEC6", 0.5)),
        ]

        for i, (text, color) in enumerate(items):
            dot = Dot(color=color, radius=0.08)
            label = Text(text, font_size=16, color=WHITE)
            label.next_to(dot, RIGHT, buff=0.1)
            item = VGroup(dot, label)
            item.shift(DOWN * i * 0.35)
            legend.add(item)

        legend.to_edge(RIGHT + UP, buff=0.5)
        return legend


class NeuronMigration3D(ThreeDScene):
    """
    Simplified version focusing on neuron migration with morphogen backdrop.
    Uses cubes for cells and shows their gradual drift.
    """

    CONFIG = {
        "camera_config": {
            "background_color": "#0a0a0a",
        },
        "simulation_steps": 40,
        "target_neurons": 15,
    }

    def construct(self):
        # Import helper functions
        from test_viz_3d import create_interesting_genome, create_mock_grid_with_data

        genome = create_interesting_genome()
        grid = create_mock_grid_with_data(
            genome,
            target_neurons=self.CONFIG["target_neurons"],
            target_edges=0
        )

        neuron_ids = list(grid.get_neuron_ids())

        # Calculate center and scale
        center = np.array([grid.size_x / 2, grid.size_y / 2, grid.size_z / 2])
        scale = 0.5
        offset = -center * scale

        # Create morphogen background (static, faded)
        self.create_morphogen_background(grid, scale, offset)

        # Create cell objects (cubes)
        cell_cubes = {}
        for nid in neuron_ids:
            pos = grid.get_cell_position(nid)
            if pos:
                manim_pos = np.array(pos) * scale + offset
                cube = Cube(side_length=0.2)
                cube.set_fill(BLUE_C, opacity=0.9)
                cube.set_stroke(WHITE, width=2)
                cube.move_to(manim_pos)
                cell_cubes[nid] = cube
                self.add(cube)

        # Create bounding box
        self.create_bounding_box(grid, scale, offset)

        # Setup camera
        frame = self.camera.frame
        frame.set_euler_angles(theta=-45 * DEGREES, phi=70 * DEGREES)
        frame.set_focal_distance(15)
        frame.move_to(offset + 1.0 * OUT)

        # Slow camera rotation
        def rotate_camera(mob, dt):
            mob.increment_theta(0.12 * dt)

        frame.add_updater(rotate_camera)

        self.wait(0.5)

        # Simulate slow neuron drift
        import random
        for step in range(self.CONFIG["simulation_steps"]):
            prev_positions = {nid: grid.get_cell_position(nid) for nid in neuron_ids}

            # Random movement
            random.shuffle(neuron_ids)
            for nid in neuron_ids:
                current_pos = grid.get_cell_position(nid)
                if not current_pos:
                    continue

                neighbors = grid.get_neighbors(current_pos)
                if neighbors and random.random() < 0.4:
                    target_pos = random.choice(neighbors)
                    is_occupied = (grid._neurons[target_pos] != 0) or (grid._progenitors[target_pos] != 0)

                    if not is_occupied:
                        grid._neurons[current_pos] = 0
                        grid._neurons[target_pos] = nid
                        grid._cell_positions[nid] = target_pos

            # Animate movements
            animations = []
            for nid in neuron_ids:
                prev_pos = prev_positions.get(nid)
                curr_pos = grid.get_cell_position(nid)

                if prev_pos and curr_pos and prev_pos != curr_pos and nid in cell_cubes:
                    new_manim_pos = np.array(curr_pos) * scale + offset
                    animations.append(cell_cubes[nid].animate.move_to(new_manim_pos))

            if animations:
                self.play(
                    AnimationGroup(*animations, lag_ratio=0.02),
                    run_time=0.2,
                    rate_func=smooth
                )

        self.wait(1.5)

    def create_morphogen_background(self, grid, scale, offset):
        """Create a faded morphogen gradient background."""
        threshold = 0.15

        for x in range(0, grid.size_x, 2):
            for y in range(0, grid.size_y, 2):
                for z in range(0, grid.size_z, 2):
                    vals = []
                    for m_idx in range(min(3, grid.num_morphogens)):
                        vals.append(grid.get_morphogen_array(m_idx)[x, y, z])

                    total = sum(vals)
                    if total > threshold:
                        r = vals[0] / max(total, 0.001) if len(vals) > 0 else 0
                        g = vals[1] / max(total, 0.001) if len(vals) > 1 else 0
                        b = vals[2] / max(total, 0.001) if len(vals) > 2 else 0

                        pos = np.array([x, y, z]) * scale + offset
                        dot = Dot3D(
                            point=pos,
                            radius=0.04,
                            color=rgb_to_color([r, g, b]),
                        )
                        dot.set_opacity(0.25)
                        self.add(dot)

    def create_bounding_box(self, grid, scale, offset):
        """Create a wireframe bounding box."""
        corners = [
            np.array([0, 0, 0]),
            np.array([grid.size_x, 0, 0]),
            np.array([grid.size_x, grid.size_y, 0]),
            np.array([0, grid.size_y, 0]),
            np.array([0, 0, grid.size_z]),
            np.array([grid.size_x, 0, grid.size_z]),
            np.array([grid.size_x, grid.size_y, grid.size_z]),
            np.array([0, grid.size_y, grid.size_z])
        ]

        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]

        for start_idx, end_idx in edges:
            start = corners[start_idx] * scale + offset
            end = corners[end_idx] * scale + offset
            line = Line3D(start, end, color="#444444", width=0.015)
            line.set_opacity(0.3)
            self.add(line)


def main():
    """Run the visualization from command line."""
    parser = argparse.ArgumentParser(description='3D Neural Development Visualization')
    parser.add_argument('--genome', '-g', type=str, help='Path to best_genome.json file')
    parser.add_argument('--scene', '-s', type=str, default='MorphogenDevelopment3D',
                       choices=['MorphogenDevelopment3D', 'NeuronMigration3D'],
                       help='Scene to render')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    # Build manimgl command
    scene_name = args.scene
    cmd = f"manimgl test_viz_3d_manim.py {scene_name} -w"

    print(f"Running: {cmd}")
    os.system(cmd)


if __name__ == "__main__":
    main()
