# cython: language_level=3
"""Nearest triangles on graded meshes, using a hierarchy of bounding boxes."""
import numpy as np
from scipy.spatial import cKDTree
from libc.math cimport sqrt, fmin, fmax, INFINITY
from libc.stdint cimport int64_t
from libc.float cimport DBL_EPSILON

# Squared plane distances and box bounds can round in opposite directions.
cdef double _tie = 16 * DBL_EPSILON


cdef inline double _dot(double *a, double *b) noexcept nogil:
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


cdef inline void _cross(double *a, double *b, double *out) noexcept nogil:
    out[0] = a[1]*b[2] - a[2]*b[1]
    out[1] = a[2]*b[0] - a[0]*b[2]
    out[2] = a[0]*b[1] - a[1]*b[0]


cdef double _distance_squared(double *x, double *triangle) noexcept nogil:
    """Project onto the plane inside the triangle and onto segments outside."""
    cdef double edge[3], offset[3], normal[3], side[3]
    cdef double best = INFINITY
    cdef double length2, t, height
    cdef bint inside = True
    cdef int i, j, k
    for k in range(3):
        edge[k] = triangle[3+k] - triangle[k]
        offset[k] = triangle[6+k] - triangle[k]
    _cross(edge, offset, normal)
    for i in range(3):
        j = (i+1) % 3
        for k in range(3):
            edge[k] = triangle[3*j+k] - triangle[3*i+k]
            offset[k] = x[k] - triangle[3*i+k]
        _cross(edge, offset, side)
        if _dot(side, normal) < 0:
            inside = False
        length2 = _dot(edge, edge)
        if length2 > 0:
            t = fmin(1., fmax(0., _dot(offset, edge) / length2))
            for k in range(3):
                offset[k] -= t * edge[k]
        best = fmin(best, _dot(offset, offset))
    if inside and _dot(normal, normal) > 0:
        for k in range(3):
            offset[k] = x[k] - triangle[k]
        height = _dot(normal, offset)
        return height * height / _dot(normal, normal)
    return best


cdef inline double _bound(double *x, double *box) noexcept nogil:
    cdef double d, result = 0
    cdef int k
    for k in range(3):
        d = fmax(0., fmax(box[k]-x[k], x[k]-box[3+k]))
        result += d*d
    return result


cdef void _visit(double *x, double *boxes, double *triangles, int64_t *order,
                 Py_ssize_t node, Py_ssize_t leaves, double *best,
                 int64_t *index) noexcept nogil:
    cdef Py_ssize_t left, right, face
    cdef double a, b, distance
    if node >= leaves:
        face = order[node - leaves]
        distance = _distance_squared(x, triangles + 9*face)
        if (distance < best[0] * (1 - _tie) or
                (distance <= best[0] * (1 + _tie) and face < index[0])):
            best[0] = distance
            index[0] = face
        return
    left = 2*node
    right = left+1
    a = _bound(x, boxes + 6*left)
    b = _bound(x, boxes + 6*right)
    if a > b:
        left, right = right, left
        a, b = b, a
    if a <= best[0] * (1 + _tie):
        _visit(x, boxes, triangles, order, left, leaves, best, index)
    if b <= best[0] * (1 + _tie):
        _visit(x, boxes, triangles, order, right, leaves, best, index)


def nearest_facets(queries, vertices, faces):
    """Return distances and original triangle indices, resolving ties by input order.

    The centroid tree orders the leaves only. Bounds enclose all three corners,
    so a coarse triangle can win even when its centre is far from the query.
    """
    triangles = np.ascontiguousarray(np.asarray(vertices)[np.asarray(faces)], dtype=np.float64)
    xyz = np.require(queries, dtype=np.float64, requirements=['C', 'W'])
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or triangles.ndim != 3
            or triangles.shape[1:] != (3, 3) or not len(triangles)):
        raise ValueError("Expected 3D queries and a nonempty array of triangles")
    cdef Py_ssize_t n = len(triangles)
    cdef Py_ssize_t leaves = 1 << (int(n)-1).bit_length()
    order = cKDTree(triangles.mean(axis=1)).indices
    boxes = np.empty((2*leaves, 6))
    boxes[leaves:, :3] = np.inf
    boxes[leaves:, 3:] = -np.inf
    boxes[leaves:leaves+n, :3] = triangles.min(axis=1)[order]
    boxes[leaves:leaves+n, 3:] = triangles.max(axis=1)[order]
    width = leaves
    while width > 1:
        children = boxes[width:2*width].reshape(-1, 2, 6)
        boxes[width//2:width, :3] = children[:, :, :3].min(axis=1)
        boxes[width//2:width, 3:] = children[:, :, 3:].max(axis=1)
        width //= 2
    distances = np.full(len(xyz), np.inf)
    indices = np.zeros(len(xyz), dtype=np.int64)
    cdef double[:, ::1] X = xyz, bounds = boxes
    cdef double[:, :, ::1] T = triangles
    cdef int64_t[::1] permutation = np.pad(order.astype(np.int64), (0, leaves-n)), idx = indices
    cdef double[::1] d = distances
    cdef Py_ssize_t i
    for i in range(len(xyz)):
        _visit(&X[i, 0], &bounds[0, 0], &T[0, 0, 0], &permutation[0], 1,
               leaves, &d[i], &idx[i])
        d[i] = sqrt(d[i])
    return distances, indices
