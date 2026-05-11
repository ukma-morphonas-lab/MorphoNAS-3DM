import os
import sys
import random
import numpy as np
from manimlib import *

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from test_viz_3d import create_interesting_genome, create_mock_grid_with_data

def catmull_rom_spline(p0, p1, p2, p3, t):
    """
    Calculate point on a Catmull-Rom spline segment between p1 and p2.
    """
    return 0.5 * (
        (2 * p1) +
        (-p0 + p2) * t +
        (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 +
        (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
    )

class SmoothNeuronMigration(ThreeDScene):
    CONFIG = {
        "camera_config": {
            "background_color": "#0a0a0a",
        },
        "simulation_steps": 25,
        "target_neurons": 25,
        "target_edges": 0,  # Focus on migration first
        "animation_run_time": 120, # 2 minutes - very slow drift
    }

    def construct(self):
        # 1. Setup Data
        genome = create_interesting_genome()
        self.grid = create_mock_grid_with_data(
            genome,
            target_neurons=self.CONFIG["target_neurons"],
            target_edges=self.CONFIG["target_edges"]
        )
        
        self.neuron_ids = list(self.grid.get_neuron_ids())
        
        # Calculate bounds and centering
        positions = [self.grid.get_cell_position(nid) for nid in self.neuron_ids if self.grid.get_cell_position(nid)]
        # Default logical size if no positions (unlikely)
        self.grid_dims = np.array([self.grid.size_x, self.grid.size_y, self.grid.size_z])
        
        # Visual scaling
        self.scale_factor = 0.5
        # Grid now starts from 0,0,0 visual coordinates as requested
        self.center_offset = np.array([0, 0, 0])
        self.visual_center = self.grid_dims * self.scale_factor / 2.0
        
        # 2. Setup Camera
        frame = self.camera.frame
        frame.set_euler_angles(
            theta=150 * DEGREES, # Opposite side (-30 + 180)
            phi=70 * DEGREES
        )
        frame.set_focal_distance(100)
        # Center the camera on the middle of the positive grid and zoom out
        frame.move_to(self.visual_center)
        # Reduce height to zoom in "just a bit closer"
        frame.set_height(8) 
        
        # Add Reference Axes - Positive only
        axes = ThreeDAxes(
            x_range=(0, self.grid.size_x, 1),
            y_range=(0, self.grid.size_y, 1),
            z_range=(0, self.grid.size_z, 1),
        )
        # Shift axes so that (0,0,0) is at global ORIGIN
        # Manim Axes might center the mobject, so we force alignment
        origin_corr = axes.c2p(0, 0, 0)
        axes.shift(-origin_corr)
        
        # Scale to match the dots
        axes.scale(self.scale_factor, about_point=ORIGIN) 
        self.add(axes)

        # 3. Create Morphogen Field (Background Grid)
        print("Creating morphogen field...")
        self.create_morphogen_field()
        
        # 4. Run Mock Simulation to Pre-calculate Trajectories
        print("Generating trajectories...")
        trajectories = self.generate_trajectories()

        # 5. Create Neuron Mobjects
        neuron_mobjects = {}
        for nid in self.neuron_ids:
            # Start position
            if nid in trajectories and len(trajectories[nid]) > 0:
                start_pos_logic = trajectories[nid][0]
                start_pos_manim = np.array(start_pos_logic) * self.scale_factor + self.center_offset
                
                # Neuron visual: larger, darker sphere (as per request "look like this picture")
                # Referencing the image: neurons are large dark blue/green spheres
                # Slightly smaller radius as requested
                sphere = Sphere(radius=0.15, resolution=(16, 16))
                sphere.set_color(interpolate_color(BLUE_E, TEAL_E, random.random()))
                sphere.set_opacity(1.0)
                sphere.set_gloss(0.3)
                sphere.move_to(start_pos_manim)
                
                neuron_mobjects[nid] = sphere
                self.add(sphere)
        
        # 6. Animation Setup
        
        # Time tracker: goes from 0 to simulation_steps
        # We'll treat 't' as the step index. t=1.5 means halfway between step 1 and 2.
        time_tracker = ValueTracker(0)

        def get_interpolated_position(nid, time_val):
            path = trajectories.get(nid, [])
            if not path:
                return np.array([0, 0, 0])
            
            # Clamp time
            max_t = len(path) - 1
            if time_val >= max_t:
                return np.array(path[-1]) * self.scale_factor + self.center_offset
            if time_val <= 0:
                return np.array(path[0]) * self.scale_factor + self.center_offset
                
            # Find segment
            idx = int(time_val)
            t_local = time_val - idx
            
            # Points for Catmull-Rom (needs 4 points: p_{-1}, p_0, p_1, p_2 for segment p_0->p_1)
            # We are interpolating between path[idx] and path[idx+1]
            p1 = np.array(path[idx])
            p2 = np.array(path[idx + 1])
            
            # Handle boundary points for spline
            p0 = np.array(path[idx - 1]) if idx > 0 else p1 - (p2 - p1) # Extrapolate backwards
            p3 = np.array(path[idx + 2]) if idx < max_t - 1 else p2 + (p2 - p1) # Extrapolate forwards
            
            logic_pos = catmull_rom_spline(p0, p1, p2, p3, t_local)
            return logic_pos * self.scale_factor + self.center_offset

        # Add Updaters
        for nid, mob in neuron_mobjects.items():
            mob.add_updater(lambda m, nid=nid: m.move_to(
                get_interpolated_position(nid, time_tracker.get_value())
            ))
            
        # 7. Play Animation
        self.play(
            time_tracker.animate.set_value(self.CONFIG["simulation_steps"]),
            frame.animate.increment_theta(30 * DEGREES), # Slowly rotate camera during migration
            run_time=self.CONFIG["animation_run_time"],
            rate_func=linear
        )
        
        self.wait(1)

    def create_morphogen_field(self):
        # Create a grid of small spheres
        dots = Group()
        count = 0
        
        # Optimize: Step by 1 but ensure we don't create too many if grid is huge
        # For 10x10x10 = 1000, it should be fine.
        
        for x in range(self.grid.size_x):
            for y in range(self.grid.size_y):
                for z in range(self.grid.size_z):
                    pos = np.array([x, y, z])
                    manim_pos = pos * self.scale_factor + self.center_offset
                    
                    # Get Morphogen values
                    m_val_attract = self.get_morphogen_val(3, x, y, z)
                    m_val_diff = self.get_morphogen_val(1, x, y, z)
                    
                    # Threshold to remove visual clutter - only show where there is some "field"
                    if m_val_attract < 0.1 and m_val_diff < 0.1:
                        continue
                        
                    # Color logic to match user image roughly:
                    # User image has LOTS of green dots, some darker.
                    # Let's map M3 (ring) to Opacity or Size, and color generally Green
                    
                    # Base Color: Light Green
                    base_color = Color(hsl=(0.3, 0.8, 0.6))
                    
                    # If high attraction, maybe darker/bluer?
                    if m_val_attract > 0.5:
                         color = interpolate_color(base_color, BLUE, (m_val_attract - 0.5)*2)
                    else:
                         color = base_color
                    
                    # Size
                    radius = 0.08 * (1 + m_val_attract) 
                    
                    dot = Sphere(radius=radius, resolution=(8, 8))
                    dot.set_color(color)
                    dot.set_opacity(0.3 + 0.4 * m_val_attract) # More opaque if more attraction
                    dot.move_to(manim_pos)
                    
                    # Store initial radius and scale for pulsing
                    dot.initial_radius = radius
                    dot.random_phase = random.random() * PI * 2
                    dot.pulse_speed = 1.0 + m_val_attract * 2.0 # Pulse faster if higher attraction
                    
                    dots.add(dot)
                    count += 1
        
        
        
        # Initialize pulse tracker
        self.pulse_tracker = ValueTracker(0)
        self.add(self.pulse_tracker)

        # Proper way with state:
        for d in dots:
            d.current_scale_factor = 1.0
            def pulse(mob):
                target_scale = 1.0 + 0.15 * np.sin(self.pulse_tracker.get_value() * mob.pulse_speed + mob.random_phase)
                rescale = target_scale / mob.current_scale_factor
                mob.scale(rescale)
                mob.current_scale_factor = target_scale
            d.add_updater(pulse)

        print(f"Created {count} morphogen dots")
        
        # Add the tracker animation to the main play call, effectively.
        # We need to make sure pulse_tracker is updating.
        self.pulse_tracker.add_updater(lambda m, dt: m.increment_value(dt))
        
        self.add(dots)
        
        # Add a bounding box for context
        self.create_grid_box()

    def create_grid_box(self):
        # Draw wireframe box
        corners = [
            np.array([0, 0, 0]),
            np.array([self.grid.size_x-1, 0, 0]),
            np.array([self.grid.size_x-1, self.grid.size_y-1, 0]),
            np.array([0, self.grid.size_y-1, 0]),
            np.array([0, 0, self.grid.size_z-1]),
            np.array([self.grid.size_x-1, 0, self.grid.size_z-1]),
            np.array([self.grid.size_x-1, self.grid.size_y-1, self.grid.size_z-1]),
            np.array([0, self.grid.size_y-1, self.grid.size_z-1])
        ]
        
        lines = []
        edges = [
            (0,1), (1,2), (2,3), (3,0), # Bottom
            (4,5), (5,6), (6,7), (7,4), # Top
            (0,4), (1,5), (2,6), (3,7)  # Pillars
        ]
        
        for i, j in edges:
            start = corners[i] * self.scale_factor + self.center_offset
            end = corners[j] * self.scale_factor + self.center_offset
            line = Line(start, end, stroke_color=GREY, stroke_opacity=0.2, stroke_width=2)
            self.add(line)

    def get_morphogen_val(self, m_idx, x, y, z):
        # Safe accessor
        if 0 <= x < self.grid.size_x and 0 <= y < self.grid.size_y and 0 <= z < self.grid.size_z:
            return self.grid._M[m_idx, x, y, z]
        return 0.0

    def generate_trajectories(self):
        """
        Run the mock simulation logic to generate full paths for all neurons.
        Returns dict: nid -> list of (x,y,z) tuples
        """
        random.seed(42) # Replicable
        trajectories = {nid: [self.grid.get_cell_position(nid)] for nid in self.neuron_ids}
        last_move_vectors = {nid: None for nid in self.neuron_ids} # For momentum/drift
        
        # Reuse logic from test_viz_3d main loop somewhat
        steps = self.CONFIG["simulation_steps"]
        
        # We need a local copy of positions because we will update them
        # (Actually we can just update the grid object since it's mock data anyway)
        
        for step in range(steps):
            # Shuffle order
            current_ids = list(self.neuron_ids)
            random.shuffle(current_ids)
            
            for nid in current_ids:
                current_pos = self.grid.get_cell_position(nid)
                if not current_pos: continue
                
                # Mock move logic
                neighbors = self.grid.get_neighbors(current_pos)
                
                # Biased random walk:
                # 1. Morphogen attraction (flow along field)
                # 2. Momentum (keep drifting in same direction)
                
                if neighbors:
                    # Calculate weights for neighbors
                    weights = []
                    candidate_moves = []
                    
                    for n_pos in neighbors:
                         # Check occupancy
                        if (self.grid._neurons[n_pos] != 0 or self.grid._progenitors[n_pos] != 0):
                            weights.append(0.0) # Occupied
                            candidate_moves.append(None)
                        else:
                            # Base weight
                            w = 1.0
                            
                            # 1. Attraction score (Morphogen gradient)
                            m_val = self.get_morphogen_val(3, *n_pos)
                            w += m_val * 5.0 
                            
                            # 2. Momentum score
                            move_vector = np.array(n_pos) - np.array(current_pos)
                            if last_move_vectors[nid] is not None:
                                # Dot product to check alignment
                                # Previous move was a vector, e.g. (1,0,0)
                                alignment = np.dot(last_move_vectors[nid], move_vector)
                                if alignment > 0:
                                    w *= 3.0 # Strong bias to continue moving in similar direction ("drift")
                            
                            weights.append(w)
                            candidate_moves.append(move_vector)
                    
                    total_w = sum(weights)
                    if total_w > 0:
                        probs = [w / total_w for w in weights]
                        # Select
                        target_idx = np.random.choice(len(neighbors), p=probs)
                        target_pos = neighbors[target_idx]
                        
                        # Move
                        self.grid._neurons[current_pos] = 0
                        self.grid._neurons[target_pos] = nid
                        self.grid._cell_positions[nid] = target_pos
                        
                        trajectories[nid].append(target_pos)
                        last_move_vectors[nid] = candidate_moves[target_idx]
                    else:
                        trajectories[nid].append(current_pos) # Stay
                else:
                    trajectories[nid].append(current_pos) # Stay
                    
        return trajectories

if __name__ == "__main__":
    # Command to run:
    # manimgl code/src/smooth_viz_3d.py SmoothNeuronMigration
    os.system("manimgl " + __file__ + " SmoothNeuronMigration -w")
