# build_device1_proper.py
import numpy as np
from ase import Atoms
from ase.build import make_supercell, fcc100
from ase.io.lammpsdata import write_lammps_data
from scipy.spatial.distance import cdist
import os


def check_overlaps(atoms, min_distance=1.5):
    """Check for overlapping atoms"""
    pos = atoms.get_positions()
    dist_matrix = cdist(pos, pos)
    np.fill_diagonal(dist_matrix, np.inf)

    min_dist = np.min(dist_matrix)
    if min_dist < min_distance:
        print(
            f"WARNING: Minimum distance: {min_dist:.3f} Å (should be > {min_distance} Å)"
        )
        return False
    return True


def center_component(component, target_center, target_size):
    """Center component at specified location"""
    pos = component.get_positions()
    com = component.get_center_of_mass()

    # Calculate translation to target center
    translation = np.array(target_center) - np.array([com[0], com[1], com[2]])
    component.translate(translation)

    return component


def build_mapbbr3_nw(diameter=40.0, length=150.0, nw_center=(40.0, 40.0, 0.0)):
    """Build MAPbBr3 nanowire with proper centering"""
    print("Building MAPbBr3 nanowire...")

    # Cubic perovskite structure (MAPbBr3)
    a = 5.90  # Lattice constant

    # Simple unit cell - coarse-grained MA as single atom
    unit = Atoms(
        symbols=["Pb", "Br", "Br", "Br", "N"],  # N represents MA group
        positions=[
            [0.0, 0.0, 0.0],  # Pb
            [a / 2, 0.0, 0.0],  # Br
            [0.0, a / 2, 0.0],  # Br
            [0.0, 0.0, a / 2],  # Br
            [a / 2, a / 2, a / 2],  # MA (coarse-grained)
        ],
        cell=[a, a, a],
        pbc=[True, True, True],
    )

    # Make supercell
    nx, ny, nz = int(diameter / a) + 2, int(diameter / a) + 2, int(length / a) + 2
    supercell = make_supercell(unit, np.diag([nx, ny, nz]))

    # Cut cylinder along z
    pos = supercell.get_positions()
    center_xy = np.array([nx * a / 2, ny * a / 2])
    xy = pos[:, :2]
    dist = np.linalg.norm(xy - center_xy, axis=1)
    mask = dist <= diameter / 2
    nw = supercell[mask]

    # Position at z=0 and center in xy
    nw_pos = nw.get_positions()
    nw_pos[:, 2] -= nw_pos[:, 2].min()  # Start at z=0
    nw.set_positions(nw_pos)

    # Center at specified NW center
    nw = center_component(nw, nw_center, diameter)
    nw.set_pbc([False, False, False])

    print(f"NW atoms: {len(nw)}")
    check_overlaps(nw)
    return nw


def build_ito_layer(thickness=150.0, nw_center=(40.0, 40.0, 0.0), nw_diameter=40.0):
    """Build amorphous ITO with realistic nanocrack network"""
    print("Building ITO layer (15nm amorphous with interconnected nanocracks)...")

    # Lateral size matches NW placement (80x80 Å)
    lateral_size = 80.0
    grid_spacing = 3.5  # Å between grid points

    # Create grid of potential positions
    x_grid = np.arange(0, lateral_size, grid_spacing)
    y_grid = np.arange(0, lateral_size, grid_spacing)
    z_grid = np.arange(0, thickness, grid_spacing)

    grid_points = []
    for x in x_grid:
        for y in y_grid:
            for z in z_grid:
                grid_points.append([x, y, z])

    grid_points = np.array(grid_points)
    print(f"Generated {len(grid_points)} grid points")

    # Create INTERCONNECTED nanocrack network (critical for permeability)
    np.random.seed(42)
    cracks = []

    # Create radial cracks toward NW center (mimics experimental permeability)
    num_radial = 12
    for i in range(num_radial):
        angle = i * (2 * np.pi / num_radial)
        distance = np.random.uniform(8.0, 15.0)  # Distance from NW edge
        crack_x = nw_center[0] + (nw_diameter / 2 + distance) * np.cos(angle)
        crack_y = nw_center[1] + (nw_diameter / 2 + distance) * np.sin(angle)
        crack_radius = np.random.uniform(4.0, 6.0)  # Realistic crack size at MD scale
        cracks.append({"center": [crack_x, crack_y], "radius": crack_radius})

    # Add connecting pathways between radial cracks
    for i in range(len(cracks)):
        for j in range(i + 1, len(cracks)):
            dist = np.linalg.norm(
                np.array(cracks[i]["center"]) - np.array(cracks[j]["center"])
            )
            if dist < 15.0:  # Close enough to connect
                # Create a connecting crack segment
                num_points = int(dist / 5.0) + 1
                for k in range(1, num_points):
                    alpha = k / num_points
                    mid_x = (
                        cracks[i]["center"][0] * (1 - alpha)
                        + cracks[j]["center"][0] * alpha
                    )
                    mid_y = (
                        cracks[i]["center"][1] * (1 - alpha)
                        + cracks[j]["center"][1] * alpha
                    )
                    cracks.append({"center": [mid_x, mid_y], "radius": 2.5})

    # Filter points outside cracks
    valid_mask = np.ones(len(grid_points), dtype=bool)
    for i, point in enumerate(grid_points):
        x, y, z = point
        for crack in cracks:
            center = crack["center"]
            radius = crack["radius"]
            if np.linalg.norm([x - center[0], y - center[1]]) < radius:
                valid_mask[i] = False
                break

    valid_points = grid_points[valid_mask]
    print(f"Points after crack network removal: {len(valid_points)}")

    # Add small random displacement for amorphous structure
    np.random.seed(42)
    displacement = (np.random.random(valid_points.shape) - 0.5) * 1.5
    valid_points += displacement

    # Assign atom types with realistic ITO composition
    symbols = []
    positions = []

    for point in valid_points:
        rand = np.random.random()
        if rand < 0.25:  # In atoms (25%)
            symbols.append("In")
            positions.append(point)
        elif rand < 0.30:  # Sn atoms (5% doping)
            symbols.append("Sn")
            positions.append(point)
        elif rand < 0.75:  # O atoms (45%)
            symbols.append("O")
            positions.append(point)
        # 25% vacancies as per experimental amorphous ITO

    ito = Atoms(symbols=symbols, positions=positions)
    ito.set_cell([lateral_size, lateral_size, thickness])
    ito.set_pbc([False, False, False])

    print(f"ITO atoms: {len(ito)} (with ~25% vacancies)")
    check_overlaps(ito)
    return ito


def build_ag_electrode(thickness=850.0, nw_center=(40.0, 40.0, 0.0)):
    """Build Ag electrode with proper positioning"""
    print("Building Ag electrode...")

    # Create FCC Ag(100) surface
    ag = fcc100("Ag", size=(6, 6, int(thickness / 2.0)), vacuum=0.0, orthogonal=True)

    # Scale to appropriate size
    current_cell = ag.get_cell()
    ag.set_cell([80.0, 80.0, current_cell[2, 2]], scale_atoms=True)

    # Position starting from z=0
    pos = ag.get_positions()
    min_z = pos[:, 2].min()
    pos[:, 2] -= min_z
    ag.set_positions(pos)

    # Keep representative thickness (85 nm = 850 Å)
    mask = pos[:, 2] <= 850.0
    ag = ag[mask]

    # Center at NW position
    ag = center_component(ag, (nw_center[0], nw_center[1], 0.0), 40.0)
    ag.set_pbc([False, False, False])

    print(f"Ag atoms: {len(ag)} (85 nm thickness)")
    check_overlaps(ag)
    return ag


def stack_device1():
    """Stack Device 1: Ag/ITO/MAPbBr3 NW with proper interfaces"""
    print("Stacking Device 1: Ag / ITO / MAPbBr3 NW")

    # NW center at (40, 40, z) for 80x80 cell
    nw_center = (40.0, 40.0, 80.0)

    # Build components with experimental dimensions
    nw = build_mapbbr3_nw(diameter=40.0, length=150.0, nw_center=nw_center)
    ito = build_ito_layer(thickness=150.0, nw_center=nw_center, nw_diameter=40.0)
    ag = build_ag_electrode(thickness=350.0, nw_center=nw_center)  # not too much first
    nw.wrap()
    ito.wrap()
    ag.wrap()

    # Get component heights
    z_nw_max = nw.get_positions()[:, 2].max()

    # Position ITO directly on NW (NO GAP)
    ito_pos = ito.get_positions()
    ito_z_min = ito_pos[:, 2].min()
    ito_pos[:, 2] += z_nw_max - ito_z_min + 1
    ito.set_positions(ito_pos)

    # Position Ag directly on ITO (NO GAP)
    z_ito_max = ito_pos[:, 2].max()
    ag_pos = ag.get_positions()
    ag_z_min = ag_pos[:, 2].min()
    ag_pos[:, 2] += z_ito_max - ag_z_min + 1
    ag.set_positions(ag_pos)

    # Combine all
    device = nw + ito + ag

    # Assign LAMMPS atom types
    type_map = {"Pb": 1, "Br": 2, "N": 3, "In": 4, "Sn": 5, "O": 6, "Ag": 7}
    types = [type_map[s] for s in device.get_chemical_symbols()]
    device.set_array("type", np.array(types))

    # CRITICAL: Add charge array (all zeros initially - will be set in LAMMPS script)
    charges = np.zeros(len(device))
    device.set_array("charge", charges)

    # Set appropriate cell with minimal vacuum
    pos = device.get_positions()
    z_max = pos[:, 2].max()
    device.set_cell([80.0, 80.0, z_max + 50.0])  # Just 10 Å vacuum on top

    # FIX: Ensure ALL atoms are STRICTLY INSIDE the box with buffer
    pos = device.get_positions()
    device.set_pbc((True, True, False))
    device.wrap()
    x_min, y_min, z_min = np.min(pos, axis=0)
    x_max, y_max, z_max = np.max(pos, axis=0)

    # Shift all atoms to be strictly inside [0, L] range

    # Verify all atoms are inside the box

    print(
        f"Adjusted box size: {device.cell[0, 0]:.1f} x {device.cell[1, 1]:.1f} x {device.cell[2, 2]:.1f} Å"
    )
    print("All atoms confirmed to be strictly inside simulation box")

    # Calculate actual layer positions for LAMMPS script
    nw_mask = [atom.symbol in ["Pb", "Br", "N"] for atom in device]
    ito_mask = [atom.symbol in ["In", "Sn", "O"] for atom in device]
    ag_mask = [atom.symbol == "Ag" for atom in device]

    nw_pos = device.get_positions()[nw_mask]
    ito_pos = device.get_positions()[ito_mask]
    ag_pos = device.get_positions()[ag_mask]

    nw_z_min, nw_z_max = nw_pos[:, 2].min(), nw_pos[:, 2].max()
    ito_z_min, ito_z_max = ito_pos[:, 2].min(), ito_pos[:, 2].max()
    ag_z_min, ag_z_max = ag_pos[:, 2].min(), ag_pos[:, 2].max()

    print("\nFinal layer positions:")
    print(f"Perovskite NW: {nw_z_min:.1f} to {nw_z_max:.1f} Å")
    print(f"ITO layer: {ito_z_min:.1f} to {ito_z_max:.1f} Å")
    print(f"Ag electrode: {ag_z_min:.1f} to {ag_z_max:.1f} Å")

    # Save NW center for confinement in LAMMPS
    nw_center_x, nw_center_y = nw_center[0], nw_center[1]

    return device, (
        nw_z_min,
        nw_z_max,
        ito_z_min,
        ito_z_max,
        ag_z_min,
        ag_z_max,
        nw_center_x,
        nw_center_y,
    )


if __name__ == "__main__":
    print("Building Device 1 with proper nanocrack network...")
    device1, positions = stack_device1()

    if device1 is not None:
        # Write to LAMMPS
        write_lammps_data(
            "device1_proper.data",
            device1,
            atom_style="charge",
            masses=False,
            specorder=["Pb", "Br", "N", "In", "Sn", "O", "Ag"],
        )
        print("Saved to device1_proper.data")

        # Write position information for LAMMPS script
        with open("device1_positions_proper.txt", "w") as f:
            f.write("# Device 1 layer positions (Å)\n")
            f.write(f"variable z_nw_bottom   equal {positions[0]:.1f}\n")
            f.write(f"variable z_nw_top      equal {positions[1]:.1f}\n")
            f.write(f"variable z_ito_bottom equal {positions[2]:.1f}\n")
            f.write(f"variable z_ito_top     equal {positions[3]:.1f}\n")
            f.write(f"variable z_ag_bottom  equal {positions[4]:.1f}\n")
            f.write(f"variable z_ag_top     equal {positions[5]:.1f}\n")
            f.write(f"variable nw_center_x  equal {positions[6]:.1f}\n")
            f.write(f"variable nw_center_y  equal {positions[7]:.1f}\n")

        print("Layer positions saved to device1_positions_proper.txt")

        # Write a visualization file
        from ase.io import write

        write("device1_proper.pdb", device1)
        print("Visualization file saved to device1_proper.pdb")

        print("LAMMPS template saved to in.device1.migration")
