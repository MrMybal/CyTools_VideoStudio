---
id: guide-lisez-moi
title: Practical guide
description: Practical guide · CyTools_VideoStudio
section: Guide
order: 20
previous: installation#start
next: troubleshooting#first-check
parent: overview
revision: c3b1542503cedc42
---

## Process everyday footage {#video}

Use Trim and Transcode for a short extract, resizing or H.264, HEVC and ProRes output. Inspect input details first and compare a frame to verify the result. Pan, zoom and easing can turn a still into a motion clip.

## Run generation and 3D workflows {#workflows}

Import or extract a compatible ComfyUI workflow and review the model paths and editable values before running it. MiniMax H3 and the Gaussian scene tools have their own optional components. Inspect reconstruction output in the preview before keeping it.

For RTX Video or DLSS, use **Enhancement → RTX Video / DLSS**. Choose **Mono** and **Plane** for standard footage. Use packed stereo layout and VR projection settings only for a source that matches them.

## Restore and upscale video {#restoration}

Install a compatible private PyTorch environment in **Components → GPU restoration**, or select an interpreter that has PyTorch, TorchVision and the restoration requirements. Configure FFmpeg and FFprobe, then use **Detect restoration devices** before selecting **Restore and upscale a video**.

| Stage | Example | How to use it |
| --- | --- | --- |
| Correct compression | SwinIR Color JPEG Q10 | Test a short range for blocks and halos. |
| Upscale | Real-ESRGAN General ×4 | Use the native scale with **scale=0**. Without weights, a larger scale uses bicubic resampling. |
| Refine | Optional 1× restoration and edge strength | Inspect motion and reduce sharpening if the detail flickers. |

Select compatible weights already on disk or download them in **GPU restoration**. PyTorch 2.6 or later is required for **.pt** and **.pth** weights. Use **device** and **gpu_index** to select the device. FP32, FP16 or BF16 depends on the model and the installed PyTorch backend. An explicitly requested unavailable GPU produces an error.

Automatic batch and tile settings use free device memory. On allocation failure, the worker reduces the batch and then the tiles of compatible models. Inspect the JSON report for the device, precision, throughput and measured memory. Restoration works frame by frame and can flicker. Input is 8-bit SDR. Output uses constant frame rate and, when enabled, the first audio track in AAC. NVENC also requires FFmpeg support and a compatible hardware encoder.

### Run restoration in Colab {#colab}

Use the supplied VideoStudio_Restoration.ipynb, the application ZIP and a GPU-enabled session. Point the notebook at the input video and weights. The GPU depends on the session assignment. Select a software H.264 or HEVC output when the assigned device has no supported encoder.
