"""BSR-Net: Building-aware Structural Restoration Network.

A structure-preserving point-cloud denoiser for large-scale architectural
LiDAR scans.  Backbone = PointCleanNet-style local encoder + Transformer
global attention, extended with three modules:

  * BGE  — Building Geometry-aware Encoder
  * NSDA — Noise-Surface Dual Attention
  * SRD  — Structural Recovery Decoder

See ``../思路.txt`` for the full research design.
"""

__version__ = "0.1.0"

from .model.bsrnet import BSRNet

__all__ = ["BSRNet", "__version__"]
