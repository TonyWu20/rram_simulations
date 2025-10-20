# build_device1_centered.py
import numpy as np
from ase import Atoms
from ase.build import make_supercell, fcc100
from ase.io.lammpsdata import write_lammps_data
from scipy.spatial.distance import cdist


def check_overlaps(atoms, min_distance=1.5):
    """Check for overlapping atoms"""
    pos = atoms.get_positions()
    dist_matrix = cdist(pos, pos)
    np.fill_diagonal(dist_matrix, np.inf)

    min_dist = np.min(dist_matrix)
    if min_dist < min_distance:
        overlaps = np.where(dist_matrix < min_distance)
        print(
            f"WARNING: Found {len(overlaps[0]) // 2} atom pairs closer than {min_distance} Å"
        )
        print(f"Minimum distance: {min_dist:.3f} Å")
        return False
    return True


def center_component(component, lateral_size):
    """Center component in xy-plane"""
    pos = component.get_positions()
    com = component.get_center_of_mass()

    # Calculate center of the desired lateral size
    center_xy = np.array([lateral_size / 2, lateral_size / 2, 0])

    # Translation to center
    translation = center_xy - np.array([com[0], com[1], 0])
    component.translate(translation)

    return component


def build_mapbbr3_nw(diameter=40.0, length=150.0, lateral_size=80.0):
    """Build MAPbBr3 nanowire - realistic but centered"""
    print("Building MAPbBr3 nanowire...")

    # Cubic perovskite structure (MAPbBr3)
    a = 5.90  # Lattice constant from PDF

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
    nw = center_component(nw, lateral_size)
    nw.set_pbc([False, False, False])

    print(f"NW atoms: {len(nw)}")
    check_overlaps(nw)
    return nw


def build_ito_layer(thickness=150.0, lateral_size=80.0):
    """Build amorphous ITO with nanocracks - realistic and centered"""
    print("Building ITO layer (15nm amorphous with nanocracks)...")

    # Use grid-based approach for efficiency
    grid_spacing = 3.5  # Å between grid points - realistic for amorphous oxide
    x_grid = np.arange(0, lateral_size, grid_spacing)
    y_grid = np.arange(0, lateral_size, grid_spacing)
    z_grid = np.arange(0, thickness, grid_spacing)

    # Create grid of potential positions
    grid_points = []
    for x in x_grid:
        for y in y_grid:
            for z in z_grid:
                grid_points.append([x, y, z])

    grid_points = np.array(grid_points)
    print(f"Generated {len(grid_points)} grid points")

    # Define realistic nanocrack regions - multiple cracks of different sizes
    cracks = [
        {"center": [lateral_size * 0.3, lateral_size * 0.3], "radius": 10.0},
        {"center": [lateral_size * 0.7, lateral_size * 0.7], "radius": 8.0},
        {"center": [lateral_size * 0.5, lateral_size * 0.8], "radius": 6.0},
        {"center": [lateral_size * 0.2, lateral_size * 0.6], "radius": 7.0},
    ]

    # Filter points outside cracks - vectorized for speed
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
    print(f"Points after crack removal: {len(valid_points)}")

    # Add small random displacement to avoid perfect grid (amorphous structure)
    np.random.seed(42)
    displacement = (np.random.random(valid_points.shape) - 0.5) * 1.5
    valid_points += displacement

    # Assign atom types with realistic ITO composition (In2O3 with Sn doping)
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
    ito = center_component(ito, lateral_size)
    ito.set_pbc([False, False, False])

    print(f"ITO atoms: {len(ito)} (with ~25% vacancies)")
    check_overlaps(ito)
    return ito


def build_ag_electrode(thickness=850.0, lateral_size=80.0):
    """Build Ag electrode - realistic FCC structure"""
    print("Building Ag electrode...")

    # Create FCC Ag(100) surface - more realistic interface
    # Adjust size to get close to desired thickness
    ag = fcc100("Ag", size=(6, 6, int(thickness / 2.0)), vacuum=0.0, orthogonal=True)

    # Scale to desired lateral size
    current_cell = ag.get_cell()
    current_size_xy = current_cell[0, 0]  # Assuming square in xy
    scale = lateral_size / current_size_xy
    ag.set_cell([lateral_size, lateral_size, current_cell[2, 2]], scale_atoms=True)

    # Ensure proper Z positioning starting from 0
    pos = ag.get_positions()
    min_z = pos[:, 2].min()
    pos[:, 2] -= min_z
    ag.set_positions(pos)

    # For computational efficiency while maintaining interface physics,
    # we'll use a representative thickness but keep the bottom interface realistic
    target_thickness = 100.0  # Reduced for computation, but maintains interface physics
    mask = pos[:, 2] <= target_thickness
    ag = ag[mask]

    # Center in xy
    ag = center_component(ag, lateral_size)
    ag.set_pbc([False, False, False])

    print(f"Ag atoms: {len(ag)} (representative thickness: {target_thickness:.1f} Å)")
    check_overlaps(ag)
    return ag, target_thickness


def stack_device1():
    """Stack Device 1: Ag/ITO/MAPbBr3 NW - all centered in xy"""
    print("Stacking Device 1: Ag / ITO / MAPbBr3 NW")

    lateral_size = 80.0  # Consistent lateral size for all components

    # Build components with experimental proportions
    nw = build_mapbbr3_nw(diameter=50.0, length=150.0, lateral_size=lateral_size)
    ito = build_ito_layer(thickness=150.0, lateral_size=lateral_size)  # 15nm
    ag, ag_thickness = build_ag_electrode(
        thickness=850.0, lateral_size=lateral_size
    )  # Representative

    # Get component heights
    z_nw_max = nw.get_positions()[:, 2].max()

    # Position ITO above NW with small gap
    ito_pos = ito.get_positions()
    ito_z_min = ito_pos[:, 2].min()
    ito_pos[:, 2] += z_nw_max + 3.0 - ito_z_min  # 3Å gap
    ito.set_positions(ito_pos)

    # Position Ag above ITO with small gap
    z_ito_max = ito_pos[:, 2].max()
    ag_pos = ag.get_positions()
    ag_z_min = ag_pos[:, 2].min()
    ag_pos[:, 2] += z_ito_max + 3.0 - ag_z_min  # 3Å gap
    ag.set_positions(ag_pos)

    # Combine all
    device = nw + ito + ag

    # Assign LAMMPS atom types
    type_map = {"Pb": 1, "Br": 2, "N": 3, "In": 4, "Sn": 5, "O": 6, "Ag": 7}
    types = [type_map[s] for s in device.get_chemical_symbols()]
    device.set_array("type", np.array(types))

    # Set appropriate cell with vacuum - centered in xy
    pos = device.get_positions()
    z_max = pos[:, 2].max()
    device.set_cell([lateral_size, lateral_size, z_max + 50.0])

    # Final centering check
    com = device.get_center_of_mass()
    center_cell = np.array([lateral_size / 2, lateral_size / 2, (z_max + 50.0) / 2])
    translation = center_cell - com
    device.translate(translation)

    print(f"Total device atoms: {len(device)}")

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

    print("\nFinal layer positions (centered in xy):")
    print(f"Perovskite NW: {nw_z_min:.1f} to {nw_z_max:.1f} Å")
    print(f"ITO layer: {ito_z_min:.1f} to {ito_z_max:.1f} Å")
    print(f"Ag electrode: {ag_z_min:.1f} to {ag_z_max:.1f} Å")

    # Check centering
    com_final = device.get_center_of_mass()
    print(
        f"Final center of mass: ({com_final[0]:.1f}, {com_final[1]:.1f}, {com_final[2]:.1f})"
    )
    print(
        f"Target center: ({lateral_size / 2:.1f}, {lateral_size / 2:.1f}, {com_final[2]:.1f})"
    )

    if not check_overlaps(device, min_distance=1.2):
        print("Attempting to fix minor overlaps...")
        # Simple overlap fix by small displacements
        pos = device.get_positions()
        for i in range(len(device)):
            for j in range(i + 1, len(device)):
                dist = np.linalg.norm(pos[i] - pos[j])
                if dist < 1.2:
                    # Move both atoms slightly apart
                    direction = pos[j] - pos[i]
                    if np.linalg.norm(direction) > 0:
                        direction = direction / np.linalg.norm(direction)
                        move_distance = (1.2 - dist) * 0.3
                        pos[i] -= direction * move_distance
                        pos[j] += direction * move_distance
        device.set_positions(pos)

        if not check_overlaps(device, min_distance=1.2):
            print(
                "Proceeding with minor overlaps - will be handled in LAMMPS minimization"
            )

    return device, (nw_z_min, nw_z_max, ito_z_min, ito_z_max, ag_z_min, ag_z_max)


if __name__ == "__main__":
    print("Building Device 1 with proper centering...")
    device1, positions = stack_device1()

    if device1 is not None:
        # Write to LAMMPS
        write_lammps_data(
            "device1_centered.data",
            device1,
            atom_style="charge",
            masses=True,
            specorder=["Pb", "Br", "N", "In", "Sn", "O", "Ag"],
        )
        print("Saved to device1_centered.data")

        # Write position information for LAMMPS script
        with open("device1_positions.txt", "w") as f:
            f.write("# Device 1 layer positions (Å) - Centered in xy\n")
            f.write(f"variable lateral_size equal 80.0\n")
            f.write(f"variable z_nw_bottom   equal {positions[0]:.1f}\n")
            f.write(f"variable z_nw_top      equal {positions[1]:.1f}\n")
            f.write(f"variable z_ito_bottom equal {positions[2]:.1f}\n")
            f.write(f"variable z_ito_top     equal {positions[3]:.1f}\n")
            f.write(f"variable z_ag_bottom  equal {positions[4]:.1f}\n")
            f.write(f"variable z_ag_top     equal {positions[5]:.1f}\n")

        print("Layer positions saved to device1_positions.txt")

        # Write a visualization file
        from ase.io import write

        write("device1_centered.pdb", device1)
        print("Visualization file saved to device1_centered.pdb")
