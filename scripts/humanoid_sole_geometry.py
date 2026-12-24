"""Exact support points for minimum foot height, without fictitious box corners."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def convex_support_vertices(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not np.isfinite(points).all():
        raise ValueError('Expected nonempty finite foot vertices (N,3)')
    points = np.unique(points, axis=0)
    if len(points) <= 4:
        return points
    try:
        return points[ConvexHull(points).vertices]
    except QhullError:
        # Flat/degenerate meshes remain exact by keeping all their vertices.
        return points


def padded_foot_support_vertices(feet):
    supports = [convex_support_vertices(points) for points in feet]
    counts = [len(points) for points in supports]
    maximum = max(counts)
    padded = [np.pad(points, ((0,maximum-len(points)),(0,0)), mode='edge') for points in supports]
    return np.stack(padded), counts


def verify_support_extrema(feet, padded_supports, atol=1e-9):
    """Check real model meshes along fixed and random directions without RNG side effects."""
    rng = np.random.default_rng(42)
    directions = np.concatenate((np.eye(3), -np.eye(3), rng.normal(size=(96,3))))
    directions /= np.linalg.norm(directions,axis=1,keepdims=True)
    maximum_error = 0.0
    for points, support in zip(feet,padded_supports):
        original = (np.asarray(points) @ directions.T).min(axis=0)
        reduced = (np.asarray(support) @ directions.T).min(axis=0)
        maximum_error = max(maximum_error,float(np.max(np.abs(original-reduced))))
    if maximum_error > atol:
        raise ValueError(f'Foot support points changed mesh support heights by {maximum_error} m')
    return maximum_error
