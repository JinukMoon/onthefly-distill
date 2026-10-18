"""The nu=2 invariant: tr(M2) duplicates M0, ||M2||_F^2 does not.

tr(M2[mu]) = sum_j f_mu(r_ij) |u_ij|^2 = M0[mu] because u_ij is a unit vector,
so the original nu=2 feature carried no information. New models use the
Frobenius norm; checkpoints and .bin files from before keep their definition.

    python -m pytest tests/
"""
import numpy as np
import pytest
import torch
from ase.build import fcc100, molecule
from ase.neighborlist import neighbor_list

from ontheflydistill import common

SPECIES = [1, 8, 29]


def _system(seed=0):
    atoms = fcc100("Cu", size=(2, 2, 3), vacuum=5.0)
    for k, xy in enumerate([(1.0, 1.0), (3.5, 3.0)]):
        w = molecule("H2O")
        w.translate([xy[0], xy[1], atoms.positions[:, 2].max() + 2.2 + k] - w.get_center_of_mass())
        atoms += w
    atoms.pbc = True
    atoms.rattle(0.05, seed=seed)
    return atoms


def _inputs(atoms, r_max):
    i, j, S = neighbor_list("ijS", atoms, r_max, self_interaction=False)
    cell = np.array(atoms.get_cell())
    return (torch.tensor(atoms.get_positions(), dtype=torch.float64),
            torch.eye(3, dtype=torch.float64),
            torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long),
            torch.tensor(np.stack([i, j], axis=1), dtype=torch.long),
            torch.tensor(S @ cell, dtype=torch.float64))


def _descriptor(nu2_form, n_mu=4):
    torch.manual_seed(1)
    d = common.MTPDescriptor(SPECIES, n_radial_basis=8, n_radial_funcs=n_mu, r_max=5.0, nu_max=2,
                             nu2_form=nu2_form).double()
    with torch.no_grad():
        d.radial_coeffs.normal_(0.0, 0.5)
    return d


def test_trace_of_m2_is_m0():
    pos, cell, z, nl, sh = _inputs(_system(), 5.0)
    d = _descriptor("trace")
    out = d(pos, cell, z, nl, sh).detach()
    n_mu = 4
    m0, tr = out[:, :n_mu], out[:, -n_mu:]
    assert torch.allclose(tr, m0, rtol=1e-12, atol=1e-12)   # the legacy feature duplicates M0


def test_frobenius_matches_an_explicit_computation():
    atoms = _system()
    pos, cell, z, nl, sh = _inputs(atoms, 5.0)
    d = _descriptor("frobenius")
    out = d(pos, cell, z, nl, sh).detach().numpy()
    # explicit M2 = sum_j f_mu u u^T, then the squared Frobenius norm
    i, j = nl[:, 0].numpy(), nl[:, 1].numpy()
    rij = (pos[j] - pos[i] + sh).numpy()
    r = np.linalg.norm(rij, axis=1)
    u = rij / r[:, None]
    with torch.no_grad():
        q = d.radial_basis(torch.tensor(r)).numpy()
        idx = {zz: k for k, zz in enumerate(SPECIES)}
        zi, zj = z.numpy()[i], z.numpy()[j]
        pair = np.array([idx[a] * len(SPECIES) + idx[b] for a, b in zip(zi, zj)])
        coeffs = d.radial_coeffs.numpy()[:, pair, :]          # (mu, p, b)
        f = np.einsum("mpb,pb->pm", coeffs, q) * (r < 5.0)[:, None]
    m2 = np.zeros((len(atoms), 4, 3, 3))
    np.add.at(m2, i, f[:, :, None, None] * (u[:, None, :, None] * u[:, None, None, :]))
    np.testing.assert_allclose(out[:, -4:], (m2 ** 2).sum(axis=(-2, -1)), rtol=1e-10, atol=1e-12)
    assert not np.allclose(out[:, -4:], out[:, :4])           # no longer M0


def test_new_models_use_frobenius_and_old_configs_stay_trace():
    from ontheflydistill import train_student
    assert train_student.CONFIG["nu2_form"] == "frobenius"
    old_cfg = {k: v for k, v in train_student.CONFIG.items() if k != "nu2_form"}
    old = common.NNMTP(**old_cfg)
    assert old.nu2_form == "trace" and old.descriptor.nu2_form == "trace"
    # a pre-fix checkpoint loads into the legacy definition with the same parameters
    new = common.NNMTP(**train_student.CONFIG)
    new.load_state_dict(old.state_dict())
    assert new.nu2_form == "frobenius"
    with pytest.raises(ValueError, match="nu2_form"):
        common.NNMTP(**{**old_cfg, "nu2_form": "tr"})


@pytest.mark.parametrize("form,magic", [("trace", b"NNMTP1"), ("frobenius", b"NNMTPF")])
def test_export_names_the_definition_in_the_magic(tmp_path, form, magic):
    cfg = {"species_list": SPECIES, "n_radial_basis": 8, "n_radial_funcs": 4, "r_max": 5.0, "hidden_dims": [8],
           "embed_dim": 4, "nu_max": 2, "nu2_form": form}
    model = common.NNMTP(**cfg)
    common.export_v1(model, cfg, str(tmp_path / "m.bin"))
    assert (tmp_path / "m.bin").read_bytes()[:6] == magic
    with pytest.raises(ValueError, match="nu2_form"):
        common.export_v1(model, {**cfg, "nu2_form": "frobenius" if form == "trace" else "trace"},
                         str(tmp_path / "x.bin"))
