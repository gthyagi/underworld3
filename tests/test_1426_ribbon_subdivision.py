"""Fixed-boundary subdivision of a sheared pair of triangular prisms."""

from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from underworld3.utilities import tetrahedral_quality as quality


@pytest.mark.level_1
@pytest.mark.tier_b
def test_prism_pair():
    """A 1 by 1 parallelogram extruded by 0.1 has volume 0.1 and 12 skin faces."""
    base = np.array([[0, 0, 0], [1, 0, 0], [-0.5, 1, 0], [0.5, 1, 0]])
    points = np.vstack([base, base + [0, 0, 0.1]])
    cells = np.array([[0, 1, 2, 6], [0, 1, 6, 5], [0, 5, 6, 4],
                      [1, 2, 3, 7], [1, 2, 7, 6], [1, 6, 7, 5]])

    def skin(tets):
        counts = Counter(f for t in tets for f in combinations(sorted(t), 3))
        assert max(counts.values()) == 2
        return {f for f, count in counts.items() if count == 1}

    result = quality._subdivide_ribbon(points, cells, 0.04)
    assert len(skin(result)) == 12
    assert skin(result) == skin(cells)
    volume6, jacobian = quality._metrics(points[result])
    np.testing.assert_allclose(volume6.sum(), 0.6, rtol=1e-13)
    assert np.all(jacobian >= 0.04)
    np.testing.assert_array_equal(quality._subdivide_ribbon(points, result, 0.04), result)
