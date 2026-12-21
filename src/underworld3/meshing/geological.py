"""Shared spherical horizons and overlapping geological object labels."""

import numpy as np
from petsc4py import PETSc
from scipy.sparse import coo_matrix


def _mean_values(x, faces):
    """Mean-value coordinates account for irregular angular sampling."""
    i, j, k = np.concatenate([np.roll(faces, r, axis=1) for r in range(3)]).T
    a, b = x[j] - x[i], x[k] - x[i]
    u, v = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    area = np.linalg.norm(np.cross(a, b), axis=1)
    if np.any(area == 0):
        raise ValueError("Degenerate horizon triangle")
    tangent = area / (u * v + (a * b).sum(axis=1))
    return coo_matrix(
        (np.r_[tangent / u, tangent / v], (np.r_[i, i], np.r_[j, k])),
        shape=(len(x), len(x)),
    ).tocsr()


def reconstruct_horizons(
    points, triangles, tetrahedra, *, fixed, max_shift, iterations=5
):
    """Smooth connected spherical horizons while protecting incident tetrahedra.

    Parameters
    ----------
    points : array (N, 3)
        Cartesian positions relative to the sphere centre.
    triangles : array (F, 3)
        Horizon vertex indices. Join both sides using common vertex IDs.
    tetrahedra : array (M, 4)
        Complete incident stars in positive VTK orientation. Use replicated
        input on all participating ranks before partitioning.
    fixed : boolean array (N,)
        Pin exterior points, open rims and intentional discontinuities.
    max_shift : float
        Maximum radial displacement in the units of points.
    iterations : int
        Number of half-relaxed mean-value averaging steps.

    Returns
    -------
    numpy.ndarray
        New coordinates with unchanged connectivity and angular positions.
        Backtracking protects weak cells and the 0.01 scaled Jacobian cutoff.
    """
    from underworld3.utilities.tetrahedral_smoothing import _signed_quality

    x = np.asarray(points, float)
    faces, cells = np.asarray(triangles), np.asarray(tetrahedra)
    fixed = np.asarray(fixed, bool)
    if fixed.shape != (len(x),) or not np.isfinite(max_shift) or max_shift < 0:
        raise ValueError(
            "Expected one constraint per point and a finite nonnegative shift"
        )
    for ids in (faces, cells):
        if ids.min() < 0 or ids.max() >= len(x):
            raise ValueError("Invalid vertex index")
    weights = _mean_values(x, faces)
    total = np.asarray(weights.sum(axis=1)).ravel()
    moving = (total > 0) & ~fixed
    radius = np.linalg.norm(x, axis=1)
    if np.any(radius[moving] <= max_shift):
        raise ValueError("Radial motion must stay away from the origin")
    target = radius.copy()
    for _ in range(iterations):
        mean = (weights @ target)[moving] / total[moving]
        target[moving] = (target[moving] + mean) / 2
    shift = np.clip(target - radius, -max_shift, max_shift)
    result = x.copy()
    stars = cells[moving[cells].any(axis=1)]
    if not len(stars):
        return result

    def quality(rows):
        return np.concatenate(
            [
                _signed_quality(result[stars[b]])
                for b in np.array_split(rows, 1 + len(rows) // 50000)
            ]
        )

    affected = np.arange(len(stars))
    initial = quality(affected)
    if not np.all(initial > 0):
        raise ValueError("Expected positive incident tetrahedra")
    floor = np.maximum(0.9 * initial, np.minimum(initial, 0.01))
    # Recheck every star touched by a rollback, including adjacent horizons.
    for step in range(16):
        result[moving] = x[moving] * (1 + shift[moving, None] / radius[moving, None])
        failed = affected[quality(affected) < floor[affected]]
        if not len(failed):
            return result
        vertices = np.unique(stars[failed])
        shift[vertices] *= 0.5 if step < 10 else 0
        changed = np.zeros(len(x), bool)
        changed[vertices] = True
        affected = np.flatnonzero(changed[stars].any(axis=1))
    raise RuntimeError("Unable to protect incident cells")


def label_geological_objects(dm, *, polylines=None, surfaces=None, volumes=None):
    """Attach overlapping dimension-specific labels to an interpolated 3D plex.

    Parameters
    ----------
    dm : PETSc.DMPlex
        Mesh before UW3 construction.
    polylines, surfaces, volumes : dict, optional
        Map unique names to local edge pairs, triangle triples or cell indices.
        Indices start at zero within the local vertex or cell stratum.
        Supply identical names on all ranks, including empty local objects.

    Returns
    -------
    dict
        Local counts by name. Labels use value 1 without closure.
    """
    if dm.getDimension() != 3 or dm.getDepth() != 3:
        raise ValueError("Expected an interpolated three-dimensional plex")
    start, end = dm.getDepthStratum(0)
    groups = {}
    for depth, objects in enumerate((polylines, surfaces, volumes), 1):
        lo, hi = dm.getDepthStratum(depth)
        for name, indices in (objects or {}).items():
            if name in groups or dm.hasLabel(name):
                raise ValueError(f"Duplicate geological label {name}")
            ids = np.asarray(indices)
            if ids.size and ids.dtype.kind not in "iu":
                raise ValueError("Expected integer indices")
            if not ids.size:
                points = []
            elif depth == 3:
                if ids.ndim != 1 or np.any((ids < 0) | (ids >= hi - lo)):
                    raise ValueError(f"Invalid cells for {name}")
                points = ids + lo
            else:
                if ids.shape != (len(ids), depth + 1) or np.any(
                    (ids < 0) | (ids >= end - start)
                ):
                    raise ValueError(f"Invalid connectivity for {name}")
                points = []
                for row in np.asarray(ids + start, dtype=PETSc.IntType):
                    entity = dm.getFullJoin(row)
                    if len(entity) != 1 or not lo <= entity[0] < hi:
                        raise ValueError(f"Missing entity in {name}")
                    points.append(int(entity[0]))
            groups[name] = np.unique(np.asarray(points, dtype=PETSc.IntType))
    for name, points in groups.items():
        dm.createLabel(name)
        index = PETSc.IS().createGeneral(points, comm=PETSc.COMM_SELF)
        dm.getLabel(name).setStratumIS(1, index)
        index.destroy()
    return {name: len(points) for name, points in groups.items()}


def blend_plate_thickness(
    points,
    thickness,
    trench_edges,
    *,
    width,
    uncertainty=None,
    top_depth=None,
    uncertainty_factor=1.0,
):
    """Continue incoming plate thickness into slab columns across a trench.

    Parameters
    ----------
    points : array (N, D)
        Replicated column locations on a common reference surface. Distances
        are Cartesian chord lengths. Use surface positions before extrusion.
    thickness : array (N,)
        Positive thicknesses on the slab footprint, with the incoming plate
        values already assigned to the shared trench vertices.
    trench_edges : integer array (E, 2)
        Pairs of indices into points defining the trench polyline.
    width : float
        Distance from the trench at which the original slab values resume,
        in the same length units as points. In adaptive mode this is the
        maximum width. Use the same length unit for all inputs.
    uncertainty : array (N,), optional
        Nonnegative local uncertainty scales. Supplying them enables adaptive
        blending. Zero leaves the sample unchanged. Depth uncertainty may be
        used as a geometric proxy, not a thickness confidence interval.
    top_depth : array (N,), optional
        Depth of the top relative to the common reference surface, positive
        down. In adaptive mode subtract the local descent from the thickness
        mismatch to continue the trench base. Defaults to a flat top.
    uncertainty_factor : float
        Maximum change in multiples of local uncertainty. This is a modelling
        choice. The absolute correction is also bounded by width.

    Returns
    -------
    numpy.ndarray
        Blended thickness. A cubic smoothstep joins the linearly interpolated
        value on the closest segment to the sampled thickness. Its weight has
        zero derivative at both ends. The trench and far field stay exact.
    """
    from scipy.spatial import cKDTree

    x = np.asarray(points, dtype=float)
    h = np.asarray(thickness, dtype=float)
    edges = np.asarray(trench_edges)
    if x.ndim != 2 or h.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("Provide one thickness per finite column location")
    if (
        not np.isfinite(width)
        or width <= 0
        or not np.isfinite(h).all()
        or np.any(h <= 0)
    ):
        raise ValueError("Thickness and width must be finite and positive")
    if (
        edges.ndim != 2
        or edges.shape[1] != 2
        or not len(edges)
        or edges.dtype.kind not in "iu"
        or edges.min() < 0
        or edges.max() >= len(x)
    ):
        raise ValueError("Expected valid trench edge indices")
    if uncertainty is None:
        if top_depth is not None or uncertainty_factor != 1.0:
            raise ValueError("Adaptive blending requires uncertainty")
    else:
        sigma = np.asarray(uncertainty, dtype=float)
        depth = (
            np.zeros_like(h)
            if top_depth is None
            else np.asarray(top_depth, dtype=float)
        )
        if sigma.shape != h.shape or not np.isfinite(sigma).all() or np.any(sigma < 0):
            raise ValueError("Expected a finite nonnegative uncertainty per column")
        if depth.shape != h.shape or not np.isfinite(depth).all():
            raise ValueError("Expected a finite top depth per column")
        if not np.isfinite(uncertainty_factor) or uncertainty_factor < 0:
            raise ValueError("Uncertainty factor must be finite and nonnegative")
    a, b = edges.T
    delta = x[b] - x[a]
    length2 = np.sum(delta**2, axis=1)
    if np.any(length2 == 0):
        raise ValueError("Trench segments must have positive length")

    # A segment within width has its midpoint within width plus half its length.
    centres = cKDTree(x[a] + delta / 2)
    candidates = centres.sparse_distance_matrix(
        cKDTree(x), width + np.sqrt(length2.max()) / 2, output_type="coo_matrix"
    )
    edge, node = candidates.row, candidates.col
    offset = x[node] - x[a[edge]]
    fraction = np.clip(np.sum(offset * delta[edge], axis=1) / length2[edge], 0, 1)
    distance = np.linalg.norm(offset - fraction[:, None] * delta[edge], axis=1)
    # Break equal-distance ties by input edge order on every rank.
    order = np.lexsort((edge, distance, node))
    rows = order[np.unique(node[order], return_index=True)[1]]
    shared = np.zeros(len(x), dtype=bool)
    shared[edges] = True
    rows = rows[(distance[rows] < width) & ~shared[node[rows]]]
    i, j = node[rows], edge[rows]
    incoming = h[a[j]] + fraction[rows] * (h[b[j]] - h[a[j]])
    t = distance[rows] / width
    result = h.copy()
    if uncertainty is None:
        result[i] = incoming + t**2 * (3 - 2 * t) * (h[i] - incoming)
        return result

    # Give large contrasts and poorly constrained samples a wider transition.
    mismatch = incoming - h[i]
    local_width = 0.5 * (width + np.minimum(width, np.abs(mismatch) + sigma[i]))
    # Continue the base across the inner third. Taper the correction with
    # zero end slopes over the outer two thirds, without overshooting either thickness.
    t = np.clip((3 * distance[rows] / local_width - 1) / 2, 0, 1)
    trench_depth = depth[a[j]] + fraction[rows] * (depth[b[j]] - depth[a[j]])
    correction = np.clip(
        mismatch + trench_depth - depth[i],
        np.minimum(0, mismatch),
        np.maximum(0, mismatch),
    )
    limit = np.minimum(width, uncertainty_factor * sigma[i])
    result[i] += np.clip(correction * (1 - t**2 * (3 - 2 * t)), -limit, limit)
    return result
