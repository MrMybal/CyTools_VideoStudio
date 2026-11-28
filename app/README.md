# CyTools VideoStudio 0.3.0

A CyUI desktop video studio for AI generation, ComfyUI workflows, motion design, RTX/DLSS upscaling, stereo 3D and Gaussian splats. Built on CyToolsCore with MCP, SDK and CLI access. FFmpeg, ComfyUI, PyTorch, NVIDIA components and model weights are optional installations.

[Project overview](../README.md) · [Français](../README.fr.md) · [Windows setup](../LISEZ-MOI.md) · [Validation evidence](Validation.md)

## Installation

Use Windows x64 and Python 3.11. In a packaged build, run `./app/install.ps1` once from the extracted root, then open `CyTools_VideoStudio.exe`. The package carries wheels for CyToolsCore and CyUI. For a source checkout, pass the platform-specific CyToolsCore 0.14.2 wheel with `-CoreWheel`. To use a local CyUI source checkout or wheel, pass `-CyUISource`.

To build the launcher, run `app/build_launcher.ps1` from an x64 Visual Studio Developer PowerShell. Current builds use that launcher to start the application's private Python. Application files and the version live under `app/`. Jobs, logs and preferences live under `data/`. Installed runtimes and downloaded packages live under `runtime/`.

For Linux testing, run `sh app/install_linux.sh /path/to/cytools_core-0.14.2-linux-wheel.whl` with the actual native wheel path, then run `sh CyTools_VideoStudio.sh`. This path targets portable FFmpeg and ComfyUI. Linux execution and macOS support remain to be validated.

## Operations and validation

| Area | Operations | Requirements and evidence |
| --- | --- | --- |
| Video | Probe, preview a frame, trim, resize, preserve stereo packing, swap eyes and encode H.264, HEVC or ProRes | FFmpeg and FFprobe. Windows probe, preview, packed stereo resize and encoding tested. |
| Motion | Animate a still image with pan, zoom and easing. Run animation and video API workflows | FFmpeg motion tested. Model-based motion uses a configured ComfyUI graph, nodes and weights. Create graphs in the ComfyUI editor. |
| Generation | Text, image/keyframe and reference conditioning, guides, validation, chained clips, Unreal scene packages and Storyboard films | MiniMax H3 bridge, its private runtime and licensed models. Frame extraction tested. Full generation is pending end-to-end validation. |
| Workflows | Run API and editor graphs, bind local files and values, inspect dependencies, and import and export workflow bundles | ComfyUI is selected in Components. The same connection serves workflow library jobs and direct API graphs. |
| Stereo 3D | Package eye pairs, estimate depth, analyse conversion, synthesize stereo, use Real-ESRGAN and register compatible custom checkpoints | Install the depth and stereo runtime and any models used by the operation. Packing is tested in the standalone Windows environment. |
| Gaussian | Video analysis, scene reconstruction, 4DAnyone synchronized views, SHARP sequences and C4G. Preview static and temporal Gaussian scenes inside the 3D Viewer | Analysis is tested. Reconstruction and model inference require end-to-end validation. |
| Enhance | Resize and enhance standard footage with RTX Video Super Resolution, DLSS SR, DLSS 5 NR or ReShade. Stereo packing and VR projections are input options | CPU resize, RTX Video, DLSS SR and DLSS 5 NR tested on Windows. ReShade awaits validation. |
| GPU restoration | Artifact reduction, neural upscaling, optional detail checkpoint and edge enhancement. Detect available accelerators, set a memory fraction and monitor the effective resolution and GPU | Optional PyTorch and Spandrel environment. SwinIR and Real-ESRGAN tested on CUDA. Headless Colab notebook and portable CPU fallback. See the [GPU restoration guide](GPU-Restoration.md). |

The app contains the engine code. In **Components → Video engines**, install the runtime packages for the operations you use. VideoStudio keeps the environments and installer logs in its own runtime directory.

For standard footage, use **Enhance → RTX Video / DLSS** with **Mono (standard video)** and **Flat (standard video)**. These are also the defaults for `enhance_nvidia` through the CLI, SDK and MCP.

The Generation tab includes MiniMax H3 scene-prompt editing and spatial memory. Export the bundled H3 compute notebook from Components and enter the bridge connection there. GPU access to H3 weights requires the operator’s license confirmation. Input-size and RAM/VRAM estimates guide the scheduler, and FFmpeg applies thread limits. See the [validation report](Validation.md).

## Models and ComfyUI

Choose an installed local server, a network endpoint or a private local ComfyUI. **Install private ComfyUI** downloads an official tagged source release and creates a separate Python environment, with a CPU or selected PyTorch build. A managed job starts its own server with private input/output paths, applies the compute and low-memory settings and stops the server after work. Sharing a running external server keeps its model cache warm.

Use **Model locations** to reference an existing model file, a folder for a particular model category or the models library of an existing ComfyUI installation. A file reference makes its parent folder visible for that model category. The workflow selects the model by the filename shown by ComfyUI. Paths work across drives and no model data is moved. For external or network ComfyUI, configure the filesystem on the server that actually loads the weights.

**Download model** transfers an HTTPS file into a selected directory, can resume interrupted transfers, accepts an optional published SHA-256 and adds the completed file to the path registry. Accept the publisher's license before starting. Use the publisher's own installer for gated models and register the resulting local file. CUDA Toolkit registration remains in **Options**. Optional PyTorch build selection installs the corresponding wheels in ComfyUI's private environment. NVIDIA driver and Toolkit installation use the publisher's installer. [ComfyUI installation](https://docs.comfy.org/installation/manual_install) · [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)

For NVIDIA effects, choose **Install RTX Video and CUDA libraries** or **Install DLSS and effects**. Availability depends on the GPU and driver. In **Depth and stereoscopy**, choose a pack or select an existing model folder. Use `stereo_model_library_register` for individual compatible checkpoints. For Gaussian scenes, use the compatible checkpoint fields or select a folder for model packs. The H3 notebook manages its model library on the machine that runs the bridge.

For a graph exported using **Save (API Format)**, set `workflow` to the JSON path. Optionally set `bindings` to entries with `node`, `input` and either `value` or `file`. The runtime imports files into the task and uploads them to the selected server. Start with the official Wan and LTX workflows from Components. The selected server must already have the graph's nodes and weights. Custom nodes run with the privileges of the ComfyUI account. Remote servers retain their own input and output files under their own lifecycle settings. [ComfyUI server API](https://github.com/Comfy-Org/ComfyUI/blob/master/openapi.yaml)

## SDK, CLI and MCP

`CyTool.json` lists the operation and backend contracts. Standalone controls and AI clients submit the same job parameters. Configure runtime prerequisites with **Components**. A host can set a network ComfyUI bearer token via `CYVIDEOSTUDIO_COMFY_TOKEN`. Operation parameters never select the host address or carry this token.

```powershell
$python = '.\runtime\python\Scripts\python.exe'
& $python .\app\tool.py describe
& $python .\app\tool.py describe-operation transcode_video
& $python .\app\tool.py invoke transcode_video --params-file .\app\params.json --export-dir D:\Exports --timeout 1800
& $python .\app\tool.py --data-dir .\data\mcp mcp
```

MCP stdio clients pass an absolute Python path, absolute `app/tool.py` and `mcp`. From the desktop, open **Components → Local MCP and SDK** and start the local server to share its queue. Copy the displayed MCP address into the client or use `tool.py --connect http://127.0.0.1:8767/v1` with the desired CLI command. In headless use, run `serve` with the Core access profiles. `tool.py` uses the native CyMCPSDK transport shipped in the 0.12.0 wheel. Temporary AI tasks import local files and delete task-owned files at cleanup. Export wanted results before finishing the task. Standalone sessions keep their results in the job directory.

For a local Python SDK client, add this `app` directory to the interpreter's import path and import `create_runtime` from `tool`. Use the runtime's client, session, submit and wait APIs. External native clients use the same versioned schema through the Core's communication SDK.

## Updates

App updates accept a GitHub release ZIP and its published SHA-256. Staging checks the application manifest. Restart after the requested app switch, or use the previous-version action in **Components**. A switch preserves `data` and the private runtime. The checked release ZIP format contains `app/` at its root. A new base dependency or native launcher version requires running the installer from the full release ZIP.

## License

Copyright © 2026 Cyberalien. VideoStudio is licensed under [GNU Affero General Public License v3.0](../LICENSE) (`AGPL-3.0-only`). CyToolsCore, CyMCPSDK and CyUI are distributed under their respective MIT licenses in [LICENCES](../LICENCES).

## Shared models with CyModelHub

CyToolsCore 0.14.2 registers the application's detected local models with CyModelHub
in the background at startup. The application can read verified compatible weights at
their shared paths. Use Options to inspect or refresh the catalogue, or use
`model_hub_sync_status` and `model_hub_sync` through CLI/MCP. Install CyModelHub separately.

Download reuse requires a matching SHA-256. Configure model storage on the server for remote ComfyUI connections.
