# VideoStudio 0.3.0 validation

## Windows x64

| Feature | Evidence |
| --- | --- |
| Runtime installation | FFmpeg 9.1, NVIDIA Video Effects SDK libraries, DLSS effects provider 24.0 and the CPU depth backend installed by the VideoStudio component installers into its private runtime. |
| Standard video | FFprobe, frame extraction, preview, stereo layout resize, trimming and still-image animation passed integration tests. |
| NVIDIA enhancement | Standard mono, flat clips exported as ProRes at 320 × 192 using CPU resize, RTX Video Super Resolution, DLSS Super Resolution and DLSS 5 NR. The hardware runs used the RTX 3090 and libraries installed in the VideoStudio runtime. Packed stereo ProRes resize with eye swap and filters also completed on the CPU. |
| Restoration | Official SwinIR Color JPEG and Real-ESRGAN General 4× checkpoints processed eight frames on the RTX 3090 with VideoStudio’s private PyTorch CUDA environment. Output measured 640 × 384, contained audio and reported the device and peak allocation. |
| Embedded media engines | MiniMax H3 frame extraction, Gaussian clip analysis, two-eye stereo packing and Video Depth Anything Small inference on the CPU completed through the public Core operations. |
| ComfyUI transport | A private ComfyUI 0.36.0 instance executed a real graph. Import, library execution and bundle export passed. A separate HTTP fixture verifies file bindings, owned-prompt cancellation and task cleanup. |
| Packaging | The Windows ZIP carries the launcher, native Core and CyUI wheels, engine sources and component catalogs. A fresh extraction started the desktop in French and opened a synthetic temporal Gaussian scene in its 3D Viewer. Gitleaks reported zero findings. |

## Validation boundaries

Full MiniMax H3 generation needs licensed checkpoints and a connected GPU bridge. Gaussian reconstruction, SHARP, C4G, 4DAnyone, ReShade, long-clip performance and end-to-end Linux and macOS behavior remain open for validation. Google Colab A100 execution, AMD ROCm, Intel XPU and Apple MPS have not been exercised in this release.

See [the operation guide](README.md) and [the GPU restoration guide](GPU-Restoration.md).
