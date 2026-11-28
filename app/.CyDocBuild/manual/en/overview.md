---
id: overview
title: CyTools_VideoStudio
description: Trim, resize and encode video, animate still images, or process footage through optional ComfyUI, restoration, stereo and Gaussian workflows.
section: Guide
order: 0
previous:
next: installation#start
revision: 0055a0d9fb5b2bd2
---

Trim, resize and encode video, animate still images, or process footage through optional ComfyUI, restoration, stereo and Gaussian workflows.

## Getting started {#getting-started}

```steps
{"items": [{"title": "Configure FFmpeg", "body": "Open **Components** and set the folder containing FFmpeg and FFprobe or install the available video component.", "result": "Both executables are available to the studio.", "troubleshooting": "Select the folder containing the executables and check it again."}, {"title": "Prepare a short transcode", "body": "Select a local clip, choose a short range and set the output dimensions and codec.", "result": "The form shows the planned output before the job starts.", "troubleshooting": "For standard footage, keep the Mono and Plane settings where the selected tool offers them."}, {"title": "Verify the result", "body": "Start the transcode and open the completed job. Compare a frame and check the resolution.", "result": "The output reports the actual dimensions and you can keep the video file.", "troubleshooting": ""}]}
```

```diagram
{"type": "flow", "title": "First workflow", "description": "See what comes before the first result.", "nodes": [{"id": "step-1", "label": "Configure FFmpeg", "x": 0, "y": 0}, {"id": "step-2", "label": "Prepare a short transcode", "x": 285, "y": 0}, {"id": "step-3", "label": "Verify the result", "x": 570, "y": 0}], "edges": [{"from": "step-1", "to": "step-2"}, {"from": "step-2", "to": "step-3"}]}
```

```image
{"id": "transcode-workspace", "src": "assets/transcode-workspace.png", "alt": "Transcoding form and video frame comparison", "controls": "minimal"}
```

## Choose a topic {#topics}

- [Installation and models](doc:installation)
- [Practical guide](doc:guide-lisez-moi)
- [Troubleshooting](doc:troubleshooting)
- [Automation and API](doc:operations)
