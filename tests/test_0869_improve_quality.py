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
def test_four_cell_ring_inserts_an_interior_vertex():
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
    mesh = uw.discretisation.Mesh(dm, simplex=True, boundaries=Walls)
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
