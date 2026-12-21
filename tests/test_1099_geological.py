import numpy as np
from petsc4py import PETSc
import pytest
import underworld3 as uw

pytestmark = pytest.mark.level_1


@pytest.mark.tier_b
def test_radial_average():
    x = np.array([[0.0, 0.0, 4.0], [3, 0, 0], [0, 3, 0], [0, 0, 1]])
    y = uw.meshing.reconstruct_horizons(
        x, [[0, 1, 2]], [[0, 2, 1, 3]], fixed=[False, True, True, True], max_shift=0.1
    )
    np.testing.assert_allclose(y[0], [0, 0, 3.9])
    np.testing.assert_array_equal(y[1:], x[1:])


@pytest.mark.tier_b
def test_objects():
    dm = PETSc.DMPlex().createFromCellList(
        3,
        np.array([[0, 2, 1, 3]], dtype=PETSc.IntType),
        np.vstack([np.zeros(3), np.eye(3)]),
        interpolate=True,
        comm=PETSc.COMM_SELF,
    )
    counts = uw.meshing.label_geological_objects(
        dm,
        polylines={"Rim": [[1, 0], [0, 1]]},
        surfaces={"Roof": [[0, 1, 2]], "Contact": [[2, 1, 0]]},
        volumes={"Crust": [0]},
    )
    assert counts == dict(Rim=1, Roof=1, Contact=1, Crust=1)
    for name, dim in [("Rim", 1), ("Roof", 2), ("Contact", 2), ("Crust", 3)]:
        a, b = dm.getDepthStratum(dim)
        assert a <= dm.getStratumIS(name, 1).getIndices().item() < b
    assert (
        dm.getStratumIS("Roof", 1).getIndices().item()
        == dm.getStratumIS("Contact", 1).getIndices().item()
    )
    with pytest.raises(ValueError):
        uw.meshing.label_geological_objects(dm, volumes={"Crust": [0]})


@pytest.mark.tier_b
def test_thin_layer_backtracking():
    # The unconstrained mean would put the top below the base at radius 3.95.
    x = np.array([[0., 0., 4.], [3., 0., 0.], [0., 3., 0.], [0., 0., 3.95]])
    y = uw.meshing.reconstruct_horizons(
        x, [[0, 1, 2]], [[0, 2, 1, 3]], fixed=[False, True, True, True], max_shift=1.
    )
    # The initial scaled Jacobian is below the cutoff, so no loss is allowed.
    np.testing.assert_array_equal(y, x)


@pytest.mark.tier_b
def test_blend_plate_thickness():
    # A ten-unit segment has thickness 90 at its midpoint. The cubic
    # weights at one quarter and one half width are 5/32 and 1/2.
    x = [[0, 0], [10, 0], [5, 1], [5, 2], [5, 4], [5, 5], [10, 2]]
    h = np.array([80, 100, 122, 122, 122, 122, 120])
    result = uw.meshing.blend_plate_thickness(x, h, [[0, 1]], width=4)
    np.testing.assert_array_equal(result, [80, 100, 95, 106, 122, 122, 110])
    np.testing.assert_array_equal(h, [80, 100, 122, 122, 122, 122, 120])


@pytest.mark.tier_b
def test_blend_rejects_degenerate_trench():
    with pytest.raises(ValueError, match="positive length"):
        uw.meshing.blend_plate_thickness([[0, 0], [0, 0]], [80, 100], [[0, 1]], width=4)


@pytest.mark.tier_b
def test_adaptive_blend_depth_and_uncertainty():
    # Width 12, contrast 8, uncertainty 4 gives a full-width taper.
    # At distance 8 the taper halves the depth-corrected change of 6.
    x = [[0, 0], [10, 0], [5, 8], [5, 2], [5, 1], [5, 12], [5, 6]]
    h = [100, 100, 92, 92, 92, 92, 98]
    result = uw.meshing.blend_plate_thickness(
        x, h, [[0, 1]], width=12, uncertainty=[0, 0, 4, 1, 0, 8, 4],
        top_depth=[0, 0, 2, 1, 1, 1, 0],
    )
    # The smaller contrast at the last column gives width 9, midpoint at 6.
    np.testing.assert_allclose(result, [100, 100, 95, 93, 92, 92, 99])


@pytest.mark.tier_b
def test_adaptive_blend_rejects_negative_uncertainty():
    with pytest.raises(ValueError, match="uncertainty"):
        uw.meshing.blend_plate_thickness(
            [[0, 0], [1, 0]], [80, 100], [[0, 1]], width=4, uncertainty=[1, -1]
        )


@pytest.mark.tier_b
def test_round_ridge_preserves_vertices_and_inherits_faces():
    x = np.array([[-1.,0,0],[1.,0,0],[0,-.4,-1],[0,.4,-1],[0,0,1],[0,1,0]])
    cells = np.array([[0,1,2,3],[0,1,3,5],[0,1,5,4],[0,1,4,2]])
    def volume6(p,t):
        v=p[t]
        return np.linalg.det(v[:,1:]-v[:,:1])
    faces=np.array([[0,1,2],[1,0,3]])
    xyz,new,ids,groups=uw.meshing.repair_geological_mesh(
        x,cells,[1,2,2,2],{"base":faces,"left":faces[:1]},
        fixed=np.zeros(6,bool),max_shift=.25,creases=[[0,1]],horizon=faces,
    )
    np.testing.assert_array_equal(xyz[:6],x)
    assert len(xyz) == 8 and len(groups["base"]) == 6 and len(groups["left"]) == 3
    assert np.all(volume6(xyz, new) > 0)
    np.testing.assert_allclose(volume6(xyz, new).sum(), volume6(x, cells).sum())
    for f in groups["base"]:
        support = np.isin(new, f).sum(axis=1) == 3
        np.testing.assert_array_equal(np.sort(ids[support]), [1, 2])
    assert np.dot(xyz[6], xyz[7]) < 0
    assert np.linalg.norm(xyz[6:], axis=1).max() <= 0.25


@pytest.mark.tier_b
def test_no_legal_refinement_preserves_input():
    x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0.001]])
    t = np.array([[0, 1, 2, 3]])
    with pytest.raises(ValueError, match="No safe local refinement"):
        uw.meshing.repair_geological_mesh(
            x, t, [1], {}, fixed=np.ones(4, bool), max_shift=0.1
        )
    np.testing.assert_array_equal(t, [[0, 1, 2, 3]])
