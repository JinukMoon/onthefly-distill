"""Frozen (FixAtoms) atoms on a slab: real force labels, left out of the loss.

ASE's constrained ``get_forces()`` returns zero for FixAtoms atoms; the teacher
MD, the labeller and the cache must store the teacher's real forces there and
the trainer must leave those atoms out of the force loss and the force MAE.
The teacher is ASE's EMT, so this runs on CPU with ase + torch only:

    python -m pytest tests/
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ase.build import fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.io import read, write
from torch.utils.data import DataLoader

from ontheflydistill import common
from ontheflydistill.frozen import frozen_mask
from ontheflydistill.teachers.ase_calculator import ASECalculatorTeacher

REPO = Path(__file__).resolve().parents[1]
N_FROZEN = 8


def _slab(rattle_seed=None, layers=4):
    """Cu(100) 2x2 (orthorhombic cell), bottom two layers frozen, vacuum inside a periodic cell."""
    atoms = fcc100("Cu", size=(2, 2, layers), vacuum=6.0)
    atoms.pbc = True
    if rattle_seed is not None:
        atoms.rattle(0.05, seed=rattle_seed)
    bottom = np.argsort(atoms.positions[:, 2])[:N_FROZEN]
    atoms.set_constraint(FixAtoms(indices=bottom))
    return atoms


def _config(tmp_path, structure):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"lmp_bin: /nonexistent/lmp\n"
        f"python_bin: {sys.executable}\n"
        f"work_dir: {tmp_path / 'run'}\n"
        "system:\n"
        f"  init_structure: {structure}\n"
        "  species: [29]\n  specorder: [Cu]\n  masses: [63.546]\n"
        "  fixed_bottom_n: 0\n  force_pbc: true\n"
        "teacher:\n  type: ase_calculator\n  calculator: \"ase.calculators.emt:EMT\"\n")
    return cfg


def _env(cfg):
    return {**os.environ, "ONTHEFLY_CONFIG": str(cfg),
            "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")}


def _real_forces(atoms):
    a = atoms.copy()
    a.set_constraint()
    a.calc = EMT()
    return a.get_forces()


def test_frozen_mask_unites_its_sources():
    atoms = _slab()
    fixed = sorted(atoms.constraints[0].get_indices())
    assert np.flatnonzero(frozen_mask(atoms)).tolist() == fixed
    bare = atoms.copy()
    bare.set_constraint()
    assert not frozen_mask(bare).any()
    bare.arrays["frozen"] = np.isin(np.arange(len(bare)), fixed)
    assert np.flatnonzero(frozen_mask(bare)).tolist() == fixed
    # an extxyz move_mask an older ASE read as a plain array: False = fixed
    old = atoms.copy()
    old.set_constraint()
    old.arrays["move_mask"] = ~np.isin(np.arange(len(old)), fixed)
    assert np.flatnonzero(frozen_mask(old)).tolist() == fixed
    partly = atoms.copy()
    partly.set_constraint()
    mm = np.ones((len(partly), 3), dtype=bool)
    mm[0] = False          # no free direction: frozen
    mm[1, 2] = False       # still free in x, y: mobile
    partly.arrays["move_mask"] = mm
    assert np.flatnonzero(frozen_mask(partly)).tolist() == [0]


def test_labeller_stores_real_forces_on_frozen_atoms(tmp_path):
    frames = [_slab(rattle_seed=s) for s in (1, 2)]
    real = [_real_forces(a) for a in frames]
    labelled = ASECalculatorTeacher(EMT).label([a.copy() for a in frames])
    for a, f in zip(labelled, real):
        m = frozen_mask(a)
        assert m.sum() == N_FROZEN and a.arrays["frozen"].sum() == N_FROZEN
        assert np.abs(a.arrays["forces"][m]).max() > 1e-3          # not FixAtoms' zeros
        np.testing.assert_allclose(a.arrays["forces"], f, atol=1e-10)
    # the extxyz round trip (whichever way this ASE writes constraints) keeps
    # them, and the cache reads the stored labels without zeroing frozen atoms
    path = tmp_path / "labelled.extxyz"
    write(path, labelled, format="extxyz")
    back = read(path, index=":")
    for a, f in zip(back, real):
        np.testing.assert_allclose(a.get_forces(apply_constraint=False), f, atol=1e-6)
        assert frozen_mask(a).sum() == N_FROZEN
    stats = common.build_cache(str(path), str(tmp_path / "c.cache.pt"), str(tmp_path / "c.data"), r_max=5.0,
                               specorder=["Cu"])
    cache = torch.load(tmp_path / "c.cache.pt", weights_only=False)
    assert stats["cache_version"] == common.CACHE_VERSION and stats["n_frozen_atoms"] == [N_FROZEN]
    for d, f in zip(cache, real):
        assert int(d["frozen"].sum()) == N_FROZEN
        np.testing.assert_allclose(d["forces"].numpy(), f, atol=1e-5)


def test_frozen_atoms_are_out_of_the_force_loss_and_the_mae(tmp_path):
    frames = ASECalculatorTeacher(EMT).label([_slab(rattle_seed=s) for s in (3, 4, 5)])
    path = tmp_path / "f.extxyz"
    write(path, frames, format="extxyz")
    common.build_cache(str(path), str(tmp_path / "f.cache.pt"), str(tmp_path / "f.data"), r_max=5.0, specorder=["Cu"])
    ds = common.CachedDataset(str(tmp_path / "f.cache.pt"))
    torch.manual_seed(0)
    model = common.NNMTP([29], 8, 4, 5.0, [8], embed_dim=4)
    batch = common.collate_fn([ds[i] for i in range(len(ds))])
    loss = common.compute_loss(model, batch, 1e-5, 10.0, "cpu").item()
    e_mae, f_mae = common.validate(model, DataLoader(ds, batch_size=8, collate_fn=common.collate_fn), "cpu")
    # change only the frozen atoms' targets: neither the loss nor the MAE moves
    for d in ds.data_list:
        d["forces"][d["frozen"]] += 100.0
    batch = common.collate_fn([ds[i] for i in range(len(ds))])
    assert common.compute_loss(model, batch, 1e-5, 10.0, "cpu").item() == pytest.approx(loss, rel=1e-6)
    e2, f2 = common.validate(model, DataLoader(ds, batch_size=8, collate_fn=common.collate_fn), "cpu")
    assert (e2, f2) == pytest.approx((e_mae, f_mae), rel=1e-6)
    # a mobile atom's target does move both
    ds.data_list[0]["forces"][~ds.data_list[0]["frozen"]] += 1.0
    batch = common.collate_fn([ds[i] for i in range(len(ds))])
    assert common.compute_loss(model, batch, 1e-5, 10.0, "cpu").item() > loss
    # a cache entry built before frozen masks (no `frozen` key) collates as all-mobile
    old = {k: v for k, v in ds.data_list[0].items() if k != "frozen"}
    assert not common.collate_fn([old])["frozen"].any()


def test_teacher_md_saves_real_forces_and_honours_teacher_structure(tmp_path):
    first = tmp_path / "first.vasp"
    second = tmp_path / "second.vasp"
    write(first, _slab(), format="vasp")
    write(second, _slab(layers=5), format="vasp")   # another composition
    cfg = _config(tmp_path, first)
    out = tmp_path / "md.extxyz"
    env = {**_env(cfg), "TEACHER_STRUCTURE": str(second)}
    subprocess.run([sys.executable, str(REPO / "scripts" / "teacher_md.py"), str(out), "4", "2"],
                   check=True, env=env, cwd=tmp_path, capture_output=True)
    frames = read(out, index=":")
    assert len(frames) >= 3 and all(len(a) == 20 for a in frames)   # TEACHER_STRUCTURE was used
    for a in frames:
        m = frozen_mask(a)
        assert m.sum() == N_FROZEN
        f = a.get_forces(apply_constraint=False)
        np.testing.assert_allclose(f, _real_forces(a), atol=1e-6)
        assert np.abs(f[m]).max() > 1e-3


def test_label_py_keeps_real_forces_on_a_fixatoms_frame(tmp_path):
    structure = tmp_path / "s.vasp"
    write(structure, _slab(), format="vasp")
    cfg = _config(tmp_path, structure)
    # .traj keeps the FixAtoms constraint on every ASE version (extxyz only on 3.23+)
    inp, out = tmp_path / "in.traj", tmp_path / "out.extxyz"
    write(inp, [_slab(rattle_seed=7)])
    assert read(inp).constraints
    subprocess.run([sys.executable, str(REPO / "scripts" / "label.py"), str(inp), str(out)],
                   check=True, env=_env(cfg), cwd=tmp_path, capture_output=True)
    (a,) = read(out, index=":")
    m = frozen_mask(a)
    assert m.sum() == N_FROZEN
    np.testing.assert_allclose(a.get_forces(apply_constraint=False), _real_forces(a), atol=1e-6)


def test_pre_crash_frames_carry_the_frozen_ids(tmp_path):
    # a two-frame LAMMPS dump of the slab (no constraints in a dump): the
    # pre-crash frames the teacher relabels carry the run's frozen ids
    slab = _slab()
    structure = tmp_path / "s.vasp"
    write(structure, slab, format="vasp")
    cfg = _config(tmp_path, structure)
    dump = tmp_path / "md.dump"
    cell = slab.cell.cellpar()
    lines = []
    for step in (0, 200):
        lines += ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", str(len(slab)),
                  "ITEM: BOX BOUNDS pp pp ff", f"0 {cell[0]}", f"0 {cell[1]}", f"0 {cell[2]}",
                  "ITEM: ATOMS id type element x y z"]
        lines += [f"{i + 1} 1 Cu {x:.6f} {y:.6f} {z:.6f}" for i, (x, y, z) in enumerate(slab.positions)]
    dump.write_text("\n".join(lines) + "\n")
    code = ("from ontheflydistill import student_md_lammps as s; "
            f"s.extract_pre_crash({str(dump)!r}, {str(tmp_path)!r}, total_ps_run=0.02, frame_spacing_ps=0.01)")
    subprocess.run([sys.executable, "-c", code], check=True, env=_env(cfg), cwd=tmp_path, capture_output=True)
    frames = read(tmp_path / "pre_crash.xyz", index=":")
    fixed = sorted(slab.constraints[0].get_indices())
    assert frames and all(np.flatnonzero(frozen_mask(a)).tolist() == fixed for a in frames)
