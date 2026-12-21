"""Local sizing on the two concentric boundaries of a global shell."""

import numpy as np
import pytest
import underworld3 as uw


@pytest.mark.level_2
@pytest.mark.tier_b
def test_graded_shell():
    shell = uw.meshing.SphericalShell(
        radiusInner=0.55, cellSize=0.24, refinement_points=[[0, 1, 0]],
        refinement_sizes=0.025, grading=0.25,
    )
    dm = shell.dm
    first, end = dm.getDepthStratum(0)
    for name, radius in (("Lower", 0.55), ("Upper", 1.0)):
        label = dm.getStratumIS(name, shell.boundaries[name].value)
        ids = label.getIndices() if label is not None else np.array([], dtype=int)
        points = shell.X.coords[ids[(ids >= first) & (ids < end)] - first]
        assert uw.mpi.comm.allreduce(len(points)) > 0
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), radius, rtol=1e-12)
    # The prescribed fine cap must be resolved even away from the CAD seam.
    assert uw.mpi.comm.allreduce(np.sum(points[:, 1] > 0.995)) >= 8
