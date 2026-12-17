"""Exact cavity repairs on a tetrahedral fan with a permitted outer cap."""

import numpy as np
import pytest
from petsc4py import PETSc
from underworld3.utilities import place_surface as ps

pytestmark = pytest.mark.level_2


def _close(count, removed, held=()):
    angles = np.arange(count) * (2 * np.pi / count)
    ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(count)))
    xyz = np.vstack(([0, 0, -1], [0, 0, 1], ring))
    cells = np.array([[1, 0, i + 2, (i + 1) % count + 2] for i in range(count)],
                     dtype=PETSc.IntType)
    dm = PETSc.DMPlex().createFromCellList(3, cells, xyz, comm=PETSc.COMM_SELF,
                                           interpolate=True)
    drop = np.zeros(count, dtype=bool)
    drop[list(removed)] = True
    try:
        _, _, result = ps._closed_shell_3d(
            dm, xyz, cells, drop, np.zeros(len(xyz), dtype=bool), set(held),
            ps._shared_point_flags(dm), "sheet", open_vertex=np.ones(len(xyz), dtype=bool))
        return np.flatnonzero(result).tolist()
    finally:
        dm.destroy()


@pytest.mark.tier_b
def test_edge_sectors():
    # Around edge (0, 1), the two gaps have lengths one and three.
    assert _close(6, [0, 2]) == [0, 1, 2]
    # Three gaps of lengths one, two and three give six shell faces.
    assert _close(9, [0, 2, 5]) == [0, 1, 2, 3, 4, 5]


@pytest.mark.tier_b
def test_protected_sector():
    assert _close(6, [0, 2], held=[1]) == [0, 2, 3, 4, 5]
    with pytest.raises(RuntimeError, match="held"):
        _close(6, [0, 2], held=[1, 4])


@pytest.mark.tier_b
def test_recheck_after_twenty_growth_steps(monkeypatch):
    # Stage a single contiguous sector one cell at a time to isolate termination.
    def staged_growth(support, drop):
        grow = np.zeros_like(drop)
        if drop.sum() < 21:
            grow[drop.sum()] = True
        return grow

    monkeypatch.setattr(ps, "_enclosed_kept_cells", staged_growth)
    assert _close(24, [0]) == list(range(21))


@pytest.mark.tier_b
def test_reject_stalled_repair(monkeypatch):
    monkeypatch.setattr(ps, "_enclosed_kept_cells", lambda support, drop: drop.copy())
    with pytest.raises(RuntimeError, match="no progress"):
        _close(6, [0])


@pytest.mark.tier_b
def test_open_fan_keeps_both_exterior_ends():
    # The two ends are connected through the exterior of the domain.
    cells = np.array([[0, 1, i, i + 1] for i in range(2, 7)])
    drop = np.array([False, True, False, True, False])
    added = ps._edge_sector_growth(None, cells, np.arange(5), (0, 1), drop, np.zeros_like(drop))
    assert added == [2]


@pytest.mark.tier_b
def test_equal_sectors_are_independent_of_cell_numbering():
    xyz = np.array([[0, 0, -1], [0, 0, 1], [1, 0, 0], [0, 1, 0],
                    [-1, 0, 0], [0, -1, 0]])
    cells = np.array([[0, 1, 2, 3], [0, 1, 3, 4], [0, 1, 4, 5], [0, 1, 5, 2]])
    drop = np.array([True, False, True, False])
    for order in (np.arange(4), np.arange(3, -1, -1)):
        added = ps._edge_sector_growth(xyz, cells[order], np.arange(4), (0, 1),
                                       drop[order], np.zeros_like(drop))
        assert order[added].tolist() == [1]
