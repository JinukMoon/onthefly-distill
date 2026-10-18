"""LAMMPS pair_style nnmtp vs the PyTorch model: same energy and forces.

Needs a LAMMPS binary built from this checkout's lammps/src (lammps/BUILD.md),
named by $LMP_BIN; skipped otherwise. A random float64 model of each nu=2
form is exported with common.export_v1 and evaluated on a Cu slab with
water (H-O pairs inside the ZBL window) by both codes. Without ZBL the two
agree to float64 round-off; with ZBL to ~1e-7, because the Python ZBL takes
the atomic numbers as float32 (`Z_i.float()`) even in a float64 model.

    LMP_BIN=/path/to/lmp python -m pytest tests/test_lammps_parity.py
"""
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from ase.io import write

from ontheflydistill import common

from test_nu2_descriptor import SPECIES, _inputs, _system

LMP = os.environ.get("LMP_BIN")
pytestmark = pytest.mark.skipif(not (LMP and os.access(LMP, os.X_OK)),
                                reason="set LMP_BIN to a LAMMPS built from this checkout's lammps/src")
SPECORDER = ["H", "O", "Cu"]
MASSES = [1.008, 15.999, 63.546]


def _model(nu2_form, zbl=True):
    cfg = {"species_list": SPECIES, "n_radial_basis": 8, "n_radial_funcs": 4, "r_max": 5.0,
           "hidden_dims": [16, 8], "embed_dim": 4, "zbl": zbl, "zbl_r_inner": 0.5, "zbl_r_outer": 2.0,
           "nu_max": 2, "nu2_form": nu2_form}
    torch.manual_seed(7)
    model = common.NNMTP(**cfg).double()
    with torch.no_grad():
        model.descriptor.radial_coeffs.normal_(0.0, 0.3)   # descriptors of order 1, not ~1e-4
        model.energy_shift.normal_(0.0, 1.0)
    return model, cfg


def _torch_energy_forces(model, atoms):
    pos, cell, z, nl, sh = _inputs(atoms, 5.0)
    model.eval()
    out = model(pos, cell, z, nl, sh, compute_forces=True)
    return float(out["energy"].detach()), out["forces"].detach().numpy()


def _lammps_energy_forces(tmp, model_bin, atoms):
    write(tmp / "s.data", atoms, format="lammps-data", specorder=SPECORDER)
    masses = "\n".join(f"mass {k + 1} {m}" for k, m in enumerate(MASSES))
    (tmp / "in.lmp").write_text(f"""units metal
atom_style atomic
atom_modify map yes
newton on
boundary p p p
read_data {tmp / 's.data'}
{masses}
pair_style nnmtp
pair_coeff * * {model_bin} {' '.join(SPECORDER)}
thermo_style custom step pe
thermo_modify format float %.12f
dump d all custom 1 {tmp / 'f.dump'} id fx fy fz
dump_modify d sort id format float %.12f
run 0
""")
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    proc = subprocess.run([LMP, "-in", str(tmp / "in.lmp"), "-log", str(tmp / "log.lammps")], capture_output=True,
                          text=True, cwd=tmp, env=env)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    lines = proc.stdout.splitlines()
    k = next(n for n, line in enumerate(lines) if line.split()[:2] == ["Step", "PotEng"])
    energy = float(lines[k + 1].split()[1])
    rows = (tmp / "f.dump").read_text().splitlines()
    start = rows.index("ITEM: ATOMS id fx fy fz") + 1
    forces = np.array([[float(v) for v in row.split()[1:]] for row in rows[start:start + len(atoms)]])
    return energy, forces, proc.stdout


@pytest.mark.parametrize("zbl,e_tol,f_tol", [(False, 1e-10, 1e-10), (True, 1e-6, 1e-6)])
@pytest.mark.parametrize("nu2_form,magic", [("frobenius", "NNMTPF"), ("trace", "NNMTP1")])
def test_lammps_matches_pytorch(tmp_path, nu2_form, magic, zbl, e_tol, f_tol):
    model, cfg = _model(nu2_form, zbl)
    model_bin = tmp_path / "model.bin"
    common.export_v1(model, cfg, str(model_bin))
    assert model_bin.read_bytes()[:6] == magic.encode()
    for seed in (0, 1, 2):
        atoms = _system(seed)
        e_t, f_t = _torch_energy_forces(model, atoms)
        e_l, f_l, out = _lammps_energy_forces(tmp_path, model_bin, atoms)
        assert f"nu2={nu2_form}" in out
        assert abs(e_l - e_t) <= e_tol * max(1.0, abs(e_t)), (seed, e_l, e_t)
        assert np.abs(f_l - f_t).max() <= f_tol, (seed, np.abs(f_l - f_t).max())
        assert np.abs(f_t).max() > 0.1   # a real force field, not a trivially small one


def test_the_two_forms_are_different_models(tmp_path):
    atoms = _system(0)
    e = {form: _torch_energy_forces(_model(form)[0], atoms)[0] for form in ("trace", "frobenius")}
    assert abs(e["trace"] - e["frobenius"]) > 1e-3
