# Third-party notices

`probe/nr_sr_probe.cpp`, `probe/ngx_caller.cpp` and `engine/cyvr_engine.cpp` follow the NGX loading, parameter and caller contract documented by
[kos94ok/ComfyUI-DLSS5-NR-Linux](https://github.com/kos94ok/ComfyUI-DLSS5-NR-Linux), MIT License,
Copyright (c) 2026 ComfyUI-DLSS5-NR contributors.
The full MIT notice is retained in `third_party/ComfyUI-DLSS5-NR-Linux-LICENSE`.

`nvngx_dlss.dll`, `nvngx_dlssnr.dll` and `_nvngx.dll` belong to NVIDIA and are not part of this repository.
This integration is unofficial/experimental and uses undocumented runtime behaviour.
Only project-owned bridge/helper binaries are distributed here; compatible NVIDIA runtimes are supplied separately.
See the reference project's [legal notes](https://github.com/kos94ok/ComfyUI-DLSS5-NR-Linux/blob/main/docs/LEGAL_NOTES.md)
for the undocumented identifiers/caller contract and the distinction between project code and NVIDIA material.
NVIDIA runtime terms apply to the separately obtained binaries; this project does not grant redistribution rights to them.

`third_party/reshadefx/` is the effect compiler of [crosire/reshade](https://github.com/crosire/reshade), unmodified,
BSD-3-Clause, Copyright (C) Patrick Mours. See `third_party/reshadefx/LICENSE.md`.

`third_party/nvOpticalFlow*.h` are NVIDIA headers under the MIT-style notice at the top of each file, obtained through
[kibblerz/DLSS5-Reshade-AIO](https://github.com/kibblerz/DLSS5-Reshade-AIO). Its Apache-2.0 motion provider informed the optical flow design.
