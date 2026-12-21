"""An almost flat radial tetrahedron inside a triangular bipyramid."""

from enum import Enum

import numpy as np
import pytest

import underworld3 as uw
from petsc4py import PETSc

pytestmark = pytest.mark.level_2


class Walls(Enum):
    Outer = 1
    Slab = 2


def _mesh(protect=False):
    points = np.array(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [1.0, -0.001, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, -0.001, 0.0],
        ]
    )
    cells = np.array([[1, 0, 2, 3], [1, 0, 3, 4], [1, 0, 4, 2]], dtype=PETSc.IntType)
    dm = PETSc.DMPlex().createFromCellList(3, cells, points, interpolate=True)
    dm.createLabel("Outer")
    dm.createLabel("Slab")
    dm.createLabel("Region")
    for i in range(3):
        dm.setLabelValue("Region", i, 12)
    for f in range(*dm.getHeightStratum(1)):
        if dm.getSupportSize(f) == 1:
            dm.setLabelValue("Outer", f, 1)
        elif protect:
            dm.setLabelValue("Slab", f, 2)
    return uw.discretisation.Mesh(dm, simplex=True, boundaries=Walls)


@pytest.mark.tier_b
def test_three_to_two_preserves_wall_and_region():
    mesh = _mesh()
    result = mesh.improve_mesh_quality()
    assert result.dm.getHeightStratum(0) == (0, 2)
    assert mesh.dm.getHeightStratum(0) == (0, 3)
    assert result.dm.getStratumSize("Region", 12) == 2
    assert result.dm.getStratumSize("Outer", 1) == 6
    assert np.array_equal(mesh.X.coords, result.X.coords)


@pytest.mark.tier_b
def test_no_repair_across_labelled_sheet():
    mesh = _mesh(protect=True)
    assert mesh.improve_mesh_quality() is mesh
    assert mesh.dm.getStratumSize("Slab", 2) == 3


@pytest.mark.tier_b
@pytest.mark.parametrize("exterior", [False, True])
def test_four_cell_ring_inserts_an_interior_vertex(exterior):
    # The almost flat base is two fixed triangles sharing the central diagonal.
    points = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, -0.001],
            [0.0, 0.5, 1.0],
            [0.0, -0.5, 1.0],
            [0.0, -1.0, -0.001],
            [0.5, 0.0, -1.0],
        ]
    )
    cells = np.array(
        [[1, 0, 2, 3], [1, 0, 3, 4], [1, 0, 4, 5], [1, 0, 5, 2], [1, 2, 5, 6]], dtype=PETSc.IntType
    )
    dm = PETSc.DMPlex().createFromCellList(3, cells, points, interpolate=True)
    dm.createLabel("Outer")
    dm.createLabel("Slab")
    # The neighbouring tetrahedron shares a labelled face of the cavity.
    v0 = dm.getDepthStratum(0)[0]
    (face_id,) = dm.getFullJoin([v0 + 1, v0 + 2, v0 + 5])
    dm.setLabelValue("Slab", int(face_id), 2)
    for face in range(*dm.getHeightStratum(1)):
        if dm.getSupportSize(face) == 1:
            dm.setLabelValue("Outer", face, 1)
    if exterior:
        dm.createLabel("Band")
        dm.setLabelValue("Band", 4, 71)
    mesh = uw.discretisation.Mesh(dm, simplex=True, boundaries=Walls)
    if exterior:
        from underworld3.utilities.place_surface import _tet_vertices
        from underworld3.utilities.tetrahedral_quality import _metrics

        result = mesh.improve_ribbon_exterior("Band", 71)
        tets = _tet_vertices(result.dm)
        band = result.cells_labelled("Band", 71)
        np.testing.assert_array_equal(np.sort(tets[band]), np.sort(cells[4:]))
        vol, q = _metrics(result.X.coords[tets])
        assert np.all(q[~band] >= 0.01)
        np.testing.assert_allclose(vol.sum(), _metrics(points[cells])[0].sum(), rtol=1e-12)
        with pytest.raises(ValueError, match="label"):
            mesh.improve_ribbon_exterior("Band", 99)
    else:
        result = mesh.improve_mesh_quality()
        assert result.dm.getHeightStratum(0) == (0, 9)
    assert result.dm.getStratumSize("Outer", 1) == 10
    assert np.array_equal(result.X.coords[:7], points)
    assert len(result.X.coords) == 8
    start = result.dm.getDepthStratum(0)[0]
    (label,) = result.dm.getFullJoin([start + 1, start + 2, start + 5])
    assert result.dm.getLabelValue("Slab", int(label)) == 2
    assert result.dm.getSupportSize(int(label)) == 2
    assert result.improve_mesh_quality() is result


@pytest.mark.tier_b
def test_invalid_target_is_refused():
    with pytest.raises(ValueError, match="min_scaled_jacobian"):
        _mesh().improve_mesh_quality(0)


@pytest.mark.tier_b
def test_smoothing_moves_only_the_free_vertex():
    # Interior point almost touching z=0 in a unit right tetrahedron.
    xyz = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.25, 0.25, 0.00001]]
    )
    cells = np.array([[1, 0, 2, 4], [1, 0, 4, 3], [1, 4, 2, 3], [4, 0, 2, 3]], dtype=PETSc.IntType)
    dm = PETSc.DMPlex().createFromCellList(3, cells, xyz, interpolate=True)
    dm.createLabel("Outer")
    dm.createLabel("Slab")
    mesh = uw.discretisation.Mesh(dm, simplex=True, boundaries=Walls)
    assert mesh.improve_mesh_quality(smooth=False) is mesh
    result = mesh.improve_mesh_quality()
    moved = result.X.coords
    assert np.array_equal(mesh.X.coords, xyz)
    assert np.array_equal(moved[:4], xyz[:4])
    assert len(moved) == 5 and moved[4, 2] > 0.001
    assert result.dm.getHeightStratum(0) == (0, 4)
    assert result.improve_mesh_quality() is result

    # A face-only fault label also protects the free corner in its closure.
    start = dm.getDepthStratum(0)[0]
    (face,) = dm.getFullJoin([start, start + 1, start + 4])
    dm.setLabelValue("Slab", int(face), 2)
    assert mesh.improve_mesh_quality() is mesh
    assert np.array_equal(mesh.X.coords, xyz)


@pytest.mark.tier_b
def test_ribbon_selection_and_protected_faces():
    mesh = _mesh()
    assert mesh.improve_ribbon_quality("Region", 13) is mesh
    result = mesh.improve_ribbon_quality("Region", 12)
    assert result.dm.getHeightStratum(0) == (0, 2)
    assert result.dm.getStratumSize("Region", 12) == 2
    assert result.dm.getStratumSize("Outer", 1) == 6
    np.testing.assert_array_equal(mesh.X.coords, result.X.coords)
    protected = _mesh(protect=True)
    assert protected.improve_ribbon_quality("Region", 12) is protected


@pytest.mark.tier_b
def test_ribbon_interior_steiner_point():
    """A fixed polyhedron admitting an interior subdivision above 0.1."""
    from underworld3.utilities import tetrahedral_quality as quality

    points = np.array([[1, 3, -2], [0, -3, 3], [0, 3, 2], [2, 1, -3], [1, 1, 3],
                       [-3, 0, -3], [-2, 2, 1], [-1, 1, 2], [0, 0, 3]], dtype=float)
    cells = np.array([[1, 3, 5, 7], [0, 3, 4, 7], [1, 3, 7, 8], [1, 3, 4, 8],
                      [3, 4, 7, 8], [0, 2, 4, 7], [2, 4, 7, 8], [1, 5, 6, 7],
                      [0, 2, 6, 7], [3, 5, 6, 7], [0, 3, 5, 6], [0, 3, 6, 7]],
                     dtype=PETSc.IntType)
    p = points[cells]
    flip = np.linalg.det(p[:, 1:] - p[:, :1]) > 0
    cells[flip] = cells[flip][:, [1, 0, 2, 3]]
    dm = PETSc.DMPlex().createFromCellList(3, cells, points, interpolate=True)
    for label in ("Outer", "Slab", "Region"):
        dm.createLabel(label)
    dm.markBoundaryFaces("Outer", 1)
    for i in range(len(cells)):
        dm.setLabelValue("Region", i, 12)
    mesh = uw.discretisation.Mesh(dm, simplex=True, boundaries=Walls)
    result = mesh.improve_ribbon_quality("Region", 12, min_scaled_jacobian=0.1, steiner=True)
    xyz = result.X.coords
    np.testing.assert_array_equal(xyz[:len(points)], points)
    assert len(xyz) > len(points)
    tets = quality.ps._tet_vertices(result.dm)
    assert len(np.unique(tets)) == len(xyz)
    volume, q = quality._metrics(xyz[tets])
    np.testing.assert_allclose(volume.sum(), quality._metrics(p)[0].sum(), rtol=1e-12)
    assert q.min() >= 0.1
    assert result.cells_labelled("Region", 12).all()
    assert result.dm.getStratumSize("Outer", 1) == dm.getStratumSize("Outer", 1)


@pytest.mark.tier_b
def test_ribbon_steiner_quality_floors():
    """A drop in count must not trade two marginal cells for a severe sliver."""
    from underworld3.utilities.tetrahedral_quality import _ribbon_floors

    q = np.array([0.004, 0.008, 0.009, 0.005, 0.0085, 0.010])
    original = np.array([True, True, True, False, False, False])
    rows, bounds = _ribbon_floors(q, original, 0.01)
    # Running spare capacity is the old cumulative count minus the new one.
    unsafe = np.array([1, 0, 0, 1, 0, 1])
    safe = np.array([1, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(np.cumsum(bounds - rows @ unsafe), [0, -1, 0])
    np.testing.assert_array_equal(np.cumsum(bounds - rows @ safe), [0, 0, 0])


@pytest.mark.tier_b
def test_reuse_cavity_vertices():
    """Split a unit tetrahedron at interior centroids without losing volume."""
    from underworld3.utilities.tetrahedral_quality import _metrics, _reuse_vertices

    x = np.zeros((7, 3))
    x[1:4] = np.eye(3)
    original = x.copy()
    cells = [(0, 1, 2, 3)]
    assert _reuse_vertices(x, cells, [4], 0.9) is None
    np.testing.assert_array_equal(x, original)
    new = _reuse_vertices(x, cells, [4, 5, 6], 0.01)
    np.testing.assert_array_equal(x[:4], original[:4])
    np.testing.assert_array_equal(np.unique(new), np.arange(7))
    np.testing.assert_allclose(x[4], 0.25)
    volume, q = _metrics(x[np.asarray(new)])
    assert len(new) == 10
    assert q.min() > 0.01
    np.testing.assert_allclose(volume.sum(), 1.0)
