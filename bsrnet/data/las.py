"""Real LiDAR (LAS) point-cloud loading utilities.

Streams the file in chunks so multi-gigabyte scans can be read without loading
everything at once.  ``load_las`` returns a float32 (N, D) array with the
requested fields (``x y z`` scaled coordinates, plus optional ``intensity``,
``red green blue``).
"""

from __future__ import annotations

import numpy as np


def load_las(
    path: str,
    max_points: int | None = None,
    fields: tuple[str, ...] = ("x", "y", "z"),
    chunk_size: int = 2_000_000,
) -> np.ndarray:
    """Stream-read ``fields`` from a LAS/LAZ file.

    Args
    ----
    path : path to a .las / .laz file.
    max_points : stop after this many points (None = read all).
    fields : attribute names (lowercase scaled coords: ``x y z``; also
             ``intensity``, ``red green blue``, ``classification`` ...).

    Returns
    -------
    (N, len(fields)) float32 array.
    """
    import laspy

    with laspy.open(path) as f:
        collected: list[np.ndarray] = []
        count = 0
        for chunk in f.chunk_iterator(chunk_size):
            arrs = [np.asarray(getattr(chunk, name)) for name in fields]
            collected.append(np.stack(arrs, axis=1).astype(np.float32))
            count += len(collected[-1])
            if max_points is not None and count >= max_points:
                break

    data = np.vstack(collected)
    if max_points is not None and len(data) > max_points:
        data = data[:max_points]
    return data
