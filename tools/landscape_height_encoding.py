"""Mirror native Landscape encoding; preserve geospatial zero and avoid clipping."""
import numpy as np

def height_scale(samples):
    values = np.asarray(samples, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError('Landscape heights must be nonempty and finite')
    maximum = float(np.max(np.abs(values)))
    scale = 100.
    while maximum >= 255 * scale / 100:
        scale *= 2
    return scale

def quantize(samples, scale):
    quantum = scale / 12800
    encoded = np.floor(32768 + np.asarray(samples) / quantum + .5)
    if np.any((encoded < 0) | (encoded > 65535)):
        raise ValueError('Landscape height encoding overflow')
    return (encoded - 32768) * quantum
