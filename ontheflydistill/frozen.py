"""Frozen atoms: which atoms of a frame are held fixed (FixAtoms).

Frozen atoms never move in the teacher MD or the student MD, so their forces
do not drive any dynamics. They are still LABELLED with the teacher's real
forces (``atoms.get_forces(apply_constraint=False)``): ASE's default
``get_forces()`` applies FixAtoms and returns zero for them, and a zero label
would train the student to predict zero force there. They are then left out of
the force loss and the force MAE (``common.compute_loss`` / ``common.validate``).

A frame's frozen atoms travel with it as a boolean per-atom ``frozen`` array,
because extxyz keeps constraints only on some ASE versions (3.23+ writes a
``move_mask`` column and restores FixAtoms on read; older versions drop them).

numpy + ase only, so the teacher MD and labelling scripts can use it without
importing torch.
"""

import numpy as np
from ase.constraints import FixAtoms


def frozen_mask(atoms):
    """Per-atom bool array, True for frozen atoms. The sources are united: a
    ``frozen`` array, a FixAtoms constraint, and a ``move_mask`` column that an
    older ASE read as a plain array (an atom with no free direction is frozen).
    A frame with none of them has no frozen atoms."""
    n = len(atoms)
    mask = np.zeros(n, dtype=bool)
    if "frozen" in atoms.arrays:
        mask |= np.asarray(atoms.arrays["frozen"], dtype=bool).reshape(n)
    for c in atoms.constraints:
        if isinstance(c, FixAtoms):
            mask[c.get_indices()] = True
    move = atoms.arrays.get("move_mask")
    if move is not None:
        mask |= ~np.asarray(move, dtype=bool).reshape(n, -1).any(axis=1)
    return mask


def label_forces(atoms):
    """The teacher's forces on every atom, frozen ones included."""
    return atoms.get_forces(apply_constraint=False)
