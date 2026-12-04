"""objectsense — camera -> object recognition -> 6-DOF pose estimation.

Implements the perception stages of the Baxter action-imitation pipeline
(Camera 2 / M2 "Object perception"): frame acquisition, object detection &
tagging, and full 3D 6-DOF pose estimation per detected object. The action
stage is intentionally out of scope (M4-M6).
"""
__version__ = "0.1.0"
