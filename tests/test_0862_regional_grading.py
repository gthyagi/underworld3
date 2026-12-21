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
