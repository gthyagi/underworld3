"""Tetrahedral shells transferred from Gmsh without mesh files."""

import numpy as np
import pytest
import underworld3 as uw

pytestmark = pytest.mark.level_2


@pytest.mark.tier_b
@pytest.mark.parametrize("kind", ["thieulot", "kramer", "regional"])
def test_memory_shell(kind, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    radii = {"Lower": 0.5, "Upper": 1.0}
    if kind == "kramer":
        radii = {"Lower": 1.22, "Internal": 2.0, "Upper": 2.22}
        mesh = uw.meshing.SphericalShellInternalBoundary(
            radiusInner=1.22, radiusOuter=2.22, radiusInternal=2.0,
            cellSize=0.25, refinement=1, in_memory=True)
    elif kind == "regional":
        mesh = uw.meshing.RegionalSphericalBox(
            radiusInner=0.5, radiusOuter=1.0, simplex=True, in_memory=True)
    else:
        mesh = uw.meshing.SphericalShell(
            radiusInner=0.5, radiusOuter=1.0, cellSize=0.2, refinement=1, in_memory=True)
    assert not list(tmp_path.rglob("*.msh*"))
    dm = mesh.dm
    first, last = dm.getDepthStratum(0)
    coords = dm.getCoordinatesLocal().array.reshape(-1, 3)
    for name, radius in radii.items():
        label = dm.getLabel(name)
        indices = [v for v in range(first, last) if label.getValue(v) >= 0]
        assert uw.mpi.comm.allreduce(len(indices)) > 0
        np.testing.assert_allclose(np.linalg.norm(coords[np.array(indices, dtype=int)-first], axis=1),
                                   radius, rtol=1.e-12)
    assert all(dm.computeCellGeometryFVM(c)[0] > 0 for c in range(*dm.getHeightStratum(0)))
    if kind != "regional":
        assert len(mesh.multigrid_levels) == 2
