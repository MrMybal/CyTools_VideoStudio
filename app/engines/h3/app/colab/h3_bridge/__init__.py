"""CyTools MiniMax H3 bridge.

The bridge is the only piece of the Tool that runs next to the GPU. It is started by the
Colab notebook (or on any Linux machine with an NVIDIA GPU), drives one ComfyUI instance
per GPU and exposes a small authenticated HTTP API that the desktop Tool calls through a
tunnel. The desktop Tool and the bridge share `spec.py` and `graph.py`, so a request that
validates on the desktop is built into the same ComfyUI graph on the GPU side.
"""

BRIDGE_VERSION = '1.1.0'
PROTOCOL = 'cytools-minimax-h3-bridge/1'
