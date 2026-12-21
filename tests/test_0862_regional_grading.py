"""Graded spherical meshes keep their shell geometry and local resolution."""
import numpy as np
import pytest

import underworld3 as uw


@pytest.mark.level_1
@pytest.mark.tier_b
def test_regional_grading():
    """A one-degree cap near the equator has a prescribed small edge scale."""
    mesh = uw.meshing.RegionalSphericalBox(
        SWcorner=[-6, -6], NEcorner=[6, 6], radiusInner=0.9, simplex=True,
        cellSize=0.028, refinement_points=[[1, 0, 0], [0.99, 0, 0]],
        refinement_sizes=[0.003, 0.006], grading=0.3,
    )
    dm = mesh.dm
    start, stop = dm.getDepthStratum(0)
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    for side, radius in (("Upper", 1), ("Lower", 0.9)):
        vertices = dm.getStratumIS(side, mesh.boundaries[side].value).getIndices().copy()
        vertices = vertices[(vertices >= start) & (vertices < stop)]
        assert vertices.size
        np.testing.assert_allclose(np.linalg.norm(xyz[vertices-start], axis=1), radius)
    from underworld3.utilities.edge_split import cell_diameters
    diameters = cell_diameters(dm)
    assert 0 < diameters.min() < 0.01
    assert 0.02 < diameters.max() < 0.09


@pytest.mark.level_1
@pytest.mark.tier_b
def test_graded_sheet_distance():
    """The near triangle's centroid can be much farther than the small facets."""
    from underworld3.utilities.place_surface import _nearest_facet, _sheet_distance_within

    large = np.array([[0., 0, 0], [100., 0, 0], [0., 100, 0]])
    small = np.array([[0., 0, 1], [0.1, 0, 1], [0., 0.1, 1]])
    vertices = np.vstack([large, small])
    faces = np.array([[0, 1, 2]] + [[3, 4, 5]] * 1024)
    queries = np.array([[.01, .01, .1], [-3., -4., 0], [.02, .02, 1.125],
                        [.05, .05, .5], [60., 60., 0]])
    for scale in (1.e-4, 1., 1.e5):
        distances, indices = _nearest_facet(queries * scale, vertices * scale, faces)
        np.testing.assert_allclose(distances / scale, [.1, 5., .125, .5, np.sqrt(200)])
        np.testing.assert_array_equal(indices, [0, 0, 1, 0, 0])
        bounded = _sheet_distance_within(queries * scale, vertices * scale, faces, scale)
        np.testing.assert_allclose(bounded[[0, 2, 3]] / scale, [.1, .125, .5])
        assert (bounded[[1, 4]] > scale).all()


@pytest.mark.level_1
@pytest.mark.tier_b
@pytest.mark.parametrize("bad", [
    {"simplex": False}, {"grading": 0}, {"refinement_points": []},
    {"refinement_sizes": 0.1}, {"refinement_sizes": np.nan},
])
def test_invalid_grading(bad):
    settings = dict(simplex=True, cellSize=0.1, refinement_points=[[1, 0, 0]],
                    refinement_sizes=0.01)
    with pytest.raises(ValueError):
        uw.meshing.RegionalSphericalBox(**(settings | bad))


@pytest.mark.level_1
@pytest.mark.tier_b
@pytest.mark.parametrize("kind", ["hex", "tet", "graded"])
@pytest.mark.parametrize("four", [False, True])
def test_regional_edges(kind, four):
    """Check both end caps and the geographic trace of every side wall."""
    corners = np.array([[-14., -5.], [6., -11.], [11., 9.], [-9., 15.]])
    extra = {}
    if four:
        extra = dict(SEcorner=corners[1], NWcorner=corners[3])
    else:
        corners[1] = [11., -5.]
        corners[3] = [-14., 9.]
    if kind == "graded":
        extra.update(cellSize=0.06, refinement_points=[[1, 0, 0]], refinement_sizes=0.03)
    mesh = uw.meshing.RegionalSphericalBox(
        1., 0.9, corners[0], corners[2], 6, 5, 3, simplex=kind != "hex", **extra
    )
    dm = mesh.dm
    start, stop = dm.getDepthStratum(0)
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    unit = np.column_stack(uw.coordinates.geographic_to_cartesian(*corners.T, 0, 1, 1))
    # Scale-free angular and relative radial tolerance for Gmsh interpolation.
    tol = 1.e-8
    for i, name in enumerate(("South", "East", "North", "West", "Upper", "Lower")):
        label = dm.getStratumIS(name, mesh.boundaries[name].value)
        ids = label.getIndices() if label else []
        # Shared vertices can have just one label. Include the face closures.
        vertices = [dm.getTransitiveClosure(int(p))[0] for p in ids]
        closure = np.unique(np.concatenate(vertices)) if vertices else np.empty(0, dtype=int)
        points = xyz[closure[(closure >= start) & (closure < stop)] - start]
        points = np.vstack(uw.mpi.comm.allgather(points))
        assert len(points)
        if i >= 4:
            np.testing.assert_allclose(np.linalg.norm(points, axis=1), (1., .9)[i - 4], rtol=tol)
            for corner in unit:
                assert np.min(np.linalg.norm(points - corner * (1., .9)[i - 4], axis=1)) < tol
        elif four:
            x, y, z = points.T
            angles = np.column_stack((np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))))
            a, b = np.radians(corners[[i, (i + 1) % 4]])
            dx, dy = b - a
            assert np.max(np.abs((angles - a) @ [-dy, dx])) < tol * np.hypot(dx, dy)
        else:
            # Legacy edges lie in a plane through the sphere centre.
            normal = np.cross(unit[i], unit[(i + 1) % 4])
            assert np.max(np.abs(points @ normal)) < tol


@pytest.mark.level_1
@pytest.mark.tier_b
@pytest.mark.parametrize("extra", [
    dict(SEcorner=[10, -10]), dict(NWcorner=[-10, 10]),
    dict(SEcorner=[10, -10], NWcorner=[10, -10]),
    dict(SEcorner=[10, -91], NWcorner=[-10, 10]),
    dict(SEcorner=[10, -10], NWcorner=[np.nan, 10]),
])
def test_invalid_regional_corners(extra):
    with pytest.raises(ValueError, match="corner"):
        uw.meshing.RegionalSphericalBox(SWcorner=[-10, -10], NEcorner=[10, 10], **extra)
