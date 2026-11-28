"""Inference side of CyTools_VideoToStereo3D.

Every module here runs inside the private engine interpreter under runtime/engine and may
import torch. Nothing here imports cytools_core, ImGui or the CyTools runtime: the SDK owns
the jobs, the identities and the scheduling, and talks to this code through worker.py only.
"""
