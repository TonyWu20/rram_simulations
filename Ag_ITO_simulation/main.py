from ase import Atoms
from ase.build import bulk
from ase.build import make_supercell
import numpy as np

# Latitce constant for cubic MAPbBr3
a = 6.0
atoms = Atoms(
    symbols=["Pb", "Br", "Br", "Br", "N"],
    positions=[
        [0.0, 0.0, 0.0],  # Pb
        [0.5, 0.0, 0.0],  # Br
        [0.0, 0.5, 0.0],  # Br
        [0.0, 0.0, 0.5],  # Br
        [0.5, 0.5, 0.5],  # MA* (N as placeholder)
    ],
    cell=[a, a, a],
    pbc=True,
)
# Create 10x10x20 supercell
P = np.diag([10, 10, 20])
supercell = make_supercell(atoms, P)


def cut_nanowire(atoms, radius, axis="z"):
    """Cut a cylindrical nanowire from a supercell."""
    positions = atoms.get_positions()
    cell = atoms.get_cell()

    # Center the structure in the xy-plane
    center_xy = np.diag(cell)[:2] / 2  # [a/2, b/2]

    if axis == "z":
        xy = positions[:, :2]
        dist_from_center = np.linalg.norm(xy - center_xy, axis=1)
        mask = dist_from_center <= radius
    else:
        raise NotImplementedError("Only z-axis supported for now")

    return atoms[mask]


# Cut a ~4 nm diameter NW (radius = 20 Å)


def main():
    nanowire = cut_nanowire(supercell, radius=20.0)  # Å
    # Assign atom types for LAMMPS
    # Type 1: Pb, Type 2: Br, Type 3: MA (N)
    symbols_to_type = {"Pb": 1, "Br": 2, "N": 3}
    types = [symbols_to_type[s] for s in nanowire.get_chemical_symbols()]

    nanowire.set_array("type", np.array(types))

    # Write LAMMPS data file
    from ase.io.lammpsdata import write_lammps_data

    write_lammps_data("MAPbBr3_NW.data", nanowire, atom_style="charge")
    print(f"Nanowire contains {len(nanowire)} atoms")


if __name__ == "__main__":
    main()
