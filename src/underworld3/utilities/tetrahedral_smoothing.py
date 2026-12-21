"""Constrained interior smoothing before local tetrahedral reconnection."""

import numpy as np
from scipy.optimize import minimize

from underworld3.utilities import place_surface as ps
from underworld3.utilities._plex_topology import closure_points
from underworld3.utilities.dm_labels import label_stratum_indices
from underworld3.utilities.reconnect import _TOPOLOGY_LABELS


def _fixed_vertices(dm, count):
    """Protect exterior, labelled entities and the partition seam."""
    fixed = ps._true_wall_vertex_mask(dm, count)
    start = dm.getChart()[0]
    v0, v1 = dm.getDepthStratum(0)
    fixed |= ps._shared_point_flags(dm)[v0 - start : v1 - start].astype(bool)
    c0, c1 = dm.getHeightStratum(0)
    for i in range(dm.getNumLabels()):
        name = dm.getLabelName(i)
        if name in _TOPOLOGY_LABELS:
            continue
        label = dm.getLabel(name)
        values = label.getValueIS()
        if values is None:
            continue
        for value in values.getIndices():
            ids = np.asarray(label_stratum_indices(label, value), dtype=np.int64)
            # A volume region may include all vertices of its cells.
            if np.any((ids >= c0) & (ids < c1)):
                continue
            for depth in (0, 1, 2):
                lo, hi = dm.getDepthStratum(depth)
                entities = ids[(ids >= lo) & (ids < hi)]
                if len(entities):
                    vertices = entities if depth == 0 else closure_points(dm, entities, 0).ravel()
                    fixed[vertices - v0] = True
    return fixed


def _signed_quality(p):
    a, b, c = (p[:, 1:] - p[:, :1]).transpose(1, 0, 2)
    volume6 = np.sum(a * np.cross(b, c), axis=1)
    lengths = np.linalg.norm(p[:, :, None] - p[:, None, :], axis=3)
    lengths[:, range(4), range(4)] = 1
    return np.sqrt(2) * volume6 / lengths.prod(axis=2).max(axis=1)


# Minimise motion in each patch. Preserve weak neighbours and limit the
# quality loss of stronger ones to 10%. The small margin keeps targets above 0.01.
def _repair(points, cells, index, ids, threshold):
    free = cells[index]
    patch = cells[ids]
    corners = points[patch]
    old = _signed_quality(corners)
    floor = np.maximum(0.90 * old, np.minimum(old, 1.01 * threshold))
    floor[ids == index] = 1.01 * threshold
    length = np.linalg.norm(np.ptp(points[free], axis=0))
    weights = (patch[:, :, None] == free).astype(float)

    def constraints(x):
        delta = x.reshape(4, 3) * length
        return _signed_quality(corners + weights @ delta) - floor

    result = minimize(
        lambda x: x @ x,
        np.zeros(12),
        method="SLSQP",
        bounds=[(-0.1, 0.1)] * 12,
        constraints={"type": "ineq", "fun": constraints},
        options={"ftol": 1e-9, "maxiter": 80},
    )
    if not result.success or constraints(result.x).min() < -1e-8:
        return
    points[free] += result.x.reshape(4, 3) * length


def _loss(x, original, scale, local, floor, penalty):
    p = original + np.vstack((scale * x.reshape(-1, 3), np.zeros(3)))[local]
    a, b, c = (p[:, 1:] - p[:, :1]).transpose(1, 0, 2)
    volume = np.sqrt(2) * np.sum(a * np.cross(b, c), axis=1)
    ab, ac, ad, bc, bd, cd = [np.linalg.norm(e, axis=1) for e in (a, b, c, b - a, c - a, c - b)]
    products = np.array([ab * ac * ad, ab * bc * bd, ac * bc * cd, ad * bd * cd]).T
    scores = volume[:, None] / products
    i, j = np.where(scores < floor[:, None])
    weight = np.minimum(1.0, 0.05 / floor[i])
    gap = (scores[i, j] - floor[i]) * weight
    # Even permutations preserve the orientation in the derivative of the signed volume.
    order = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])
    verts = order[j]
    corners = p[i[:, None], verts]
    edges = corners[:, 1:] - corners[:, :1]
    grad = (
        np.sqrt(2) * np.cross(edges[:, [1, 2, 0]], edges[:, [2, 0, 1]]) / products[i, j, None, None]
    )
    grad -= scores[i, j, None, None] * edges / np.sum(edges**2, axis=2, keepdims=True)
    # Sum contributions at shared vertices. The final row collects fixed corners.
    g = np.zeros((len(scale) + 1, 3))
    ids = local[i[:, None], verts]
    grad *= (gap * weight)[:, None, None]
    np.add.at(g, ids[:, 1:], grad)
    np.add.at(g, ids[:, 0], -grad.sum(axis=1))
    return 0.5 * (gap @ gap + penalty * (x @ x)), (g[:-1] * scale).ravel() + penalty * x


def _smooth(points, cells, quality, fixed, threshold):
    """Reduce displacements subject to a corner quality floor on each star."""
    targets = np.flatnonzero(quality < threshold)
    if not len(targets) or fixed[cells[targets]].all():
        return points
    points = points.copy()
    # DMPlex orders tetrahedra oppositely to the positive determinant convention.
    cells = cells[:, [1, 0, 2, 3]].copy()
    severe = targets[quality[targets] < threshold / 100]
    if len(severe):
        # Solve disjoint stars independently only when all corners are free.
        from scipy.sparse import csr_matrix

        rows = np.flatnonzero(np.isin(cells, np.unique(cells[severe])).any(axis=1))
        incidence = csr_matrix(
            (
                np.ones(4 * len(rows), dtype=bool),
                (cells[rows].ravel(), np.repeat(np.arange(len(rows)), 4)),
            ),
            shape=(len(points), len(rows)),
        )
        claimed = set()
        for i in severe:
            if fixed[cells[i]].any():
                continue
            ids = rows[np.unique(incidence[cells[i]].indices)]
            if claimed.isdisjoint(ids):
                _repair(points, cells, i, ids, threshold)
                claimed.update(ids)
        quality[rows] = _signed_quality(points[cells[rows]])
        targets = np.flatnonzero(quality < threshold)
    moving = np.unique(cells[targets])
    updated = points.copy()
    # Expand only where neighbouring cells still violate a constraint.
    # A small buffer above the acceptance floors allows for optimisation error.
    for exponent in range(4, 13):
        moving = moving[~fixed[moving]]
        if not len(moving):
            break
        affected = np.flatnonzero(np.isin(cells, moving).any(axis=1))
        patch = cells[affected]
        index = np.full(len(points), len(moving))
        index[moving] = np.arange(len(moving))
        local = index[patch]
        original = points[patch]
        scale = np.full(len(moving) + 1, np.inf)
        np.minimum.at(scale, local, np.linalg.norm(np.ptp(original, axis=1), axis=1)[:, None])
        scale = scale[:-1, None]
        floor = np.maximum(0.912 * quality[affected], 1.06 * threshold)
        initial = ((updated[moving] - points[moving]) / scale).ravel()
        result = minimize(
            _loss,
            initial,
            args=(original, scale, local, floor, 10.0 ** (-exponent)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 200, "ftol": 1e-14, "gtol": 1e-9, "maxcor": 5},
        )
        updated[moving] = points[moving] + scale * result.x.reshape(-1, 3)
        q = _signed_quality(updated[patch])
        if np.all(q > threshold) and np.all(q >= 0.9 * quality[affected]):
            quality[affected] = q
            return updated
        moving = np.union1d(moving, patch[q < floor - threshold * 0.001])
    # An infeasible joint solve must not compromise neighbouring cells.
    return points
