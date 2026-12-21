"""Local reconnection and bounded refinement of conforming geological meshes."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import minimize


def _scores(x, cells):
    from underworld3.utilities.tetrahedral_smoothing import _signed_quality

    return np.concatenate(
        [_signed_quality(x[t]) for t in np.array_split(cells, 1 + len(cells) // 50000)]
    )


def _reconnect(x, cells, regions, q, threshold, depth):
    """Repartition disjoint cavities. Their outer faces and material are fixed."""
    from underworld3.utilities.tetrahedral_quality import _faces, _subdivide_ribbon

    bad = np.flatnonzero(q < threshold)
    incident = np.isin(cells, np.unique(cells[bad])).any(1)
    adjacent = defaultdict(list)
    for i in np.flatnonzero(incident):
        for face in _faces(cells[i]):
            adjacent[face].append(i)
    removed = set()
    added = []
    labels = []
    for seed in bad[np.argsort(q[bad])]:
        if seed in removed:
            continue
        group = {seed}
        for _ in range(depth):
            group.update(
                {
                    j
                    for k in group
                    for f in _faces(cells[k])
                    for j in adjacent[f]
                    if j not in removed and regions[j] == regions[seed]
                }
            )
        old = cells[sorted(group)]
        new = _subdivide_ribbon(x, old, threshold)
        if new is old:
            continue
        reverse = _scores(x, new) < 0
        new[reverse] = new[reverse][:, [1, 0, 2, 3]]
        removed.update(group)
        added.append(new)
        labels.extend([regions[seed]] * len(new))
    if not removed:
        return cells, regions, q
    keep = np.ones(len(cells), bool)
    keep[list(removed)] = False
    new = np.vstack(added)
    return (
        np.vstack((cells[keep], new)),
        np.r_[regions[keep], labels],
        np.r_[q[keep], _scores(x, new)],
    )


def _children(rows, vertices, index):
    """Subdivide a complete edge or face star, keeping the parent's orientation."""
    mask = np.isin(rows, vertices).sum(1) == len(vertices)
    children = [np.where(rows[mask] == v, index, rows[mask]) for v in vertices]
    return np.vstack([rows[~mask], *children]), mask


def _bisect(x, tags, cells, edges):
    events = []
    for a, b, fraction in edges:
        events.append(((a, b), len(x)))
        cells, mask = _children(cells, (a, b), len(x))
        tags = np.r_[tags[~mask], tags[mask], tags[mask]]
        x = np.vstack((x, x[a] + fraction * (x[b] - x[a])))
    return x, cells, tags, events


def _fit(x, cells, first, threshold, limit):
    """Optimise only inserted points in the complete incident stars."""
    from underworld3.utilities.tetrahedral_smoothing import _loss

    t = cells[(cells >= first).any(1)]
    corners = x[t]
    n = len(x) - first
    local = np.where(t < first, n, t - first)
    scale = np.full((n, 1), limit)
    floor = np.full(len(t), 1.06 * threshold)
    initial = x[first:].copy()
    step = np.zeros(3 * n)
    # An inscribed cube gives a hard Euclidean displacement bound.
    bound = 1 / np.sqrt(3)
    for penalty in (1.0e-6, 1.0e-9):
        result = minimize(
            _loss,
            step,
            args=(corners, scale, local, floor, penalty),
            bounds=[(-bound, bound)] * len(step),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 500, "gtol": 1.0e-10, "ftol": 1.0e-15},
        )
        step = result.x
        x[first:] = initial + scale * step.reshape(-1, 3)
        if _scores(x, t).min() >= threshold:
            return True
    return False


def _proposals(x, cells, cell, threshold):
    """For narrow gaps, grade an entire vertex star toward the short edge."""
    edges = np.array(list(combinations(sorted(cell), 2)))
    length = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    a, b = edges[length.argmin()]
    if length.min() < 0.05 * length.max():
        ring = np.setdiff1d(cells[np.isin(cells, [a, b]).sum(1) == 2], [a, b])
        yield [(i, j, 0.5) for i in (a, b) for j in ring]
        for i, j in [(a, b), (b, a)]:
            other = np.setdiff1d(cells[(cells == i).any(1)], [i, j])
            radii = np.linalg.norm(x[other] - x[i], axis=1)
            spacing = length.min() / threshold
            yield [(i, other[k], min(0.6, spacing / radii[k])) for k in np.argsort(-radii)]
    for i in np.argsort(-length):
        yield [(*edges[i], 0.5)]


def _refine(x, cells, regions, q, threshold, limit, locked):
    events = []
    while np.any(q < threshold):
        seed = np.argmin(q)
        cell = cells[seed]
        mask = np.isin(cells, cell).any(1)
        patch = cells[mask]
        for edges in _proposals(x, patch, cell, threshold):
            if any(locked[i] and locked[j] for i, j, _ in edges):
                continue
            y, new, tags, steps = _bisect(x, regions[mask], patch, edges)
            if not _fit(y, new, len(x), threshold, limit):
                continue
            x = y
            cells = np.vstack([cells[~mask], new])
            regions = np.r_[regions[~mask], tags]
            q = np.r_[q[~mask], _scores(x, new)]
            events.extend(steps)
            locked = np.r_[locked, np.zeros(len(steps), bool)]
            break
        else:
            raise ValueError(f"No safe local refinement for {cell} at {q[seed]}")
    return x, cells, regions, events


def _round(x, cells, regions, faces, edge, limit):
    """Round a ridge in the plane normal to its edge with one point on each side."""
    pair = faces[np.isin(faces, edge).sum(1) == 2]
    opposite = np.setdiff1d(pair, edge)
    if len(pair) != 2 or len(opposite) != 2:
        raise ValueError("A crease needs two adjacent triangles")
    centre = x[edge].mean(0)
    axis = x[edge[1]] - x[edge[0]]
    length = np.linalg.norm(axis)
    axis /= length
    vectors = x[opposite] - centre
    vectors -= np.outer(vectors @ axis, axis)
    heights = np.linalg.norm(vectors, axis=1)
    directions = vectors / heights[:, None]
    inward = directions.sum(0)
    side = directions[0] - directions[1]
    if directions[0] @ directions[1] <= 0:
        raise ValueError("Expected a fold sharper than a right angle")
    inward /= np.linalg.norm(inward)
    side /= np.linalg.norm(side)
    # The two rays in cross-section form a 102.7 degree opening, so
    # the surface normal turns by 77.3 degrees. Both new points are
    # within the displacement bound of the original edge midpoint.
    size = min(length / 16, limit / 2, heights.min() / 4)
    events = []
    for v, sign in zip(opposite, [1, -1]):
        face = (*edge, v)
        point = centre + size * (0.8 * inward + sign * side)
        mask = np.isin(cells, face).sum(1) == 3
        new, _ = _children(cells[mask], face, len(x))
        events.append((face, len(x)))
        cells = np.vstack([cells[~mask], new])
        regions = np.r_[regions[~mask], np.tile(regions[mask], 3)]
        x = np.vstack([x, point])
        if not np.all(_scores(x, new) > 0):
            raise ValueError("Rounding would invert a cell")
    return x, cells, regions, events


def repair_geological_mesh(
    points,
    cells,
    materials,
    surfaces,
    *,
    fixed,
    max_shift,
    threshold=0.01,
    creases=(),
    horizon=None,
):
    """Repair material tetrahedra by local reconnection and refinement.

    Parameters
    ----------
    points, cells : arrays
        Complete replicated Cartesian geometry and positive VTK tetrahedra.
        Apply before partitioning. Every original position remains fixed.
    materials : array
        One region ID per cell. Distinct regions must delimit each interface.
    surfaces : dict
        Triangle arrays indexed by name. Overlapping labels are permitted.
        All faces must separate materials or lie on the exterior.
    fixed : boolean array
        Vertices of exterior and line labels whose edges cannot be split.
    max_shift : float
        Bound on the displacement of an inserted point from its parent
        simplex, in coordinate units. Only new points may move.
    threshold : float
        Required minimum scaled Jacobian.
    creases : sequence of vertex pairs
        Interior ridge edges with bends greater than 90 degrees to round.
    horizon : array, optional
        Triangles of the complete, consistently joined surface containing
        the requested creases.

    Returns
    -------
    tuple
        Coordinates, tetrahedra, material IDs and inherited triangle groups.
        Child faces retain their parent's labels and orientation. Throws
        ValueError if a repair fails. Inputs are left unchanged.
    """
    x = np.asarray(points, dtype=float)
    cells = np.asarray(cells)
    tags = np.asarray(materials)
    locked = np.asarray(fixed, bool)
    if not 0 < threshold < 1 or not np.isfinite(max_shift) or max_shift <= 0:
        raise ValueError("Expected a positive movement limit and a threshold in (0,1)")
    if locked.shape != (len(x),) or tags.shape != (len(cells),):
        raise ValueError("Supply one constraint per vertex and one material per cell")
    if (
        cells.ndim != 2
        or cells.shape[1] != 4
        or cells.dtype.kind not in "iu"
        or not len(cells)
        or cells.min() < 0
        or cells.max() >= len(x)
    ):
        raise ValueError("Expected valid tetrahedral vertex indices")
    if x.shape != (len(x), 3) or not np.isfinite(x).all():
        raise ValueError("Expected finite Cartesian coordinates")
    q = _scores(x, cells)
    if not np.all(q > 0):
        raise ValueError("Expected positive tetrahedra")
    # Revisit smaller cavities after a neighbouring subdivision opens a new diagonal.
    for depth in (2, 2, 3, 3, 4):
        if q.min() >= threshold:
            break
        cells, tags, q = _reconnect(x, cells, tags, q, threshold, depth)
    events = []
    for edge in creases:
        if len(edge) != 2 or min(edge) < 0 or max(edge) >= len(points) or edge[0] == edge[1]:
            raise ValueError("Invalid crease edge")
        if horizon is None or locked[list(edge)].any():
            raise ValueError("A crease requires an unprotected internal horizon edge")
        x, cells, tags, steps = _round(
            x, cells, tags, np.asarray(horizon), np.asarray(edge), max_shift
        )
        events.extend(steps)
        locked = np.r_[locked, False, False]
        for face, index in steps:
            horizon, _ = _children(horizon, face, index)
    x, cells, tags, steps = _refine(x, cells, tags, _scores(x, cells), threshold, max_shift, locked)
    groups = {name: np.asarray(faces) for name, faces in surfaces.items()}
    for simplex, index in events + steps:
        for name, faces in groups.items():
            if np.any(faces == simplex[0]):
                groups[name], _ = _children(faces, simplex, index)
    return x, cells, tags, groups
