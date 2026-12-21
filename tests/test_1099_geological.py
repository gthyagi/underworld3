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
