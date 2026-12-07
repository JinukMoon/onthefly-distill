"""energy_shift is fitted from the training frames before training: per-species
least squares on atom counts (minimum norm), so the student starts at the
teacher's absolute energy level instead of 0 eV/atom.

    python -m pytest tests/
"""
import numpy as np
import torch

from ontheflydistill import common

SPECIES = [1, 8, 44]


def _model():
    return common.NNMTP(species_list=SPECIES, n_radial_basis=4, n_radial_funcs=2, r_max=4.0, nu_max=2,
                        embed_dim=4, hidden_dims=[8], activation="silu")


def _frame(counts, e):
    z = np.concatenate([np.full(n, s) for s, n in zip(SPECIES, counts)])
    return {"species": torch.tensor(z, dtype=torch.long), "energy": torch.tensor(e, dtype=torch.float32)}


def test_independent_compositions_recover_the_species_energies():
    ref = np.array([-3.0, -7.5, -9.2])
    comps = [(4, 2, 10), (2, 4, 10), (0, 3, 12), (6, 1, 8)]
    frames = [_frame(c, float(np.dot(c, ref))) for c in comps]
    shift, rms = common.fit_energy_shift(_model(), frames)
    assert np.allclose(shift, ref, atol=1e-4) and rms < 1e-5


def test_collinear_compositions_fit_every_frame():
    # H = 2 O - 3 at fixed Ru, as in a water/hydroxyl pool: the counts matrix is rank 2,
    # the species energies are not identified, the frame energies still are
    ref = np.array([-3.0, -7.5, -9.2])
    comps = [(2 * o - 3, o, 144) for o in (129, 140, 145)]
    frames = [_frame(c, float(np.dot(c, ref)) + d) for c, d in zip(comps, (0.01, -0.02, 0.01))]
    model = _model()
    shift, rms = common.fit_energy_shift(model, frames)
    counts = np.array(comps, dtype=float)
    per_atom_err = np.abs(counts @ shift - counts @ ref) / counts.sum(axis=1)
    assert per_atom_err.max() < 1e-4 and rms < 1e-4
    assert torch.allclose(model.energy_shift.detach().double(), torch.tensor(shift), atol=1e-5)


def test_one_composition_gives_its_mean_energy_per_atom():
    comps = [(4, 2, 10)] * 3
    frames = [_frame(c, e) for c, e in zip(comps, (-140.0, -141.6, -139.2))]
    shift, _ = common.fit_energy_shift(_model(), frames)
    counts = np.array(comps[0], dtype=float)
    assert abs(counts @ shift / counts.sum() - np.mean([-140.0, -141.6, -139.2]) / counts.sum()) < 1e-6


def test_atomic_energies_carry_zbl_and_sum_to_the_total():
    """validate(), the loss and the verifier sum atomic_energies; LAMMPS computes the
    total energy. Both include ZBL, so the scored energy is the deployed one."""
    from ase.build import molecule
    from ase.neighborlist import neighbor_list
    atoms = molecule("H2O")
    atoms.positions[1] = atoms.positions[0] + [0.6, 0.0, 0.0]   # a close contact: ZBL is large
    atoms.cell = [8, 8, 8]
    atoms.pbc = True
    model = common.NNMTP(species_list=[1, 8], n_radial_basis=4, n_radial_funcs=2, r_max=4.0, nu_max=2,
                         embed_dim=4, hidden_dims=[8], zbl=True, zbl_r_inner=0.5, zbl_r_outer=2.0).double()
    i, j, S = neighbor_list("ijS", atoms, 4.0, self_interaction=False)
    args = (torch.tensor(atoms.positions), torch.eye(3, dtype=torch.float64),
            torch.tensor(atoms.numbers), torch.tensor(np.stack([i, j], 1)),
            torch.tensor(S @ np.array(atoms.cell), dtype=torch.float64))
    out = model(*args, compute_forces=False)
    assert torch.isclose(out["atomic_energies"].sum(), out["energy"])
    model.use_zbl = False
    no_zbl = model(*args, compute_forces=False)["energy"]
    assert float(out["energy"] - no_zbl) > 1.0   # the close contact's repulsion is in the sum
