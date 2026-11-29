<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="app/Documentation/Documentation.html#/en/overview/getting-started">Offline manual</a><br>
      <a href="app/README.md">Technical guide</a><br>
      <a href="app/Validation.md">Validation</a><br>
      <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"></td>
    <td width="300" align="right" valign="top">
      <a href="LICENSE"><strong>AGPL-3.0-only</strong></a><br>
      <strong>0.3.0 · In development</strong><br>
      <sub>Windows x64 · Linux x64</sub>
    </td>
  </tr>
</table>

## CyInstaller releases

Windows setup and Linux packages are published in [GitHub Releases](https://github.com/MrMybal/CyTools_VideoStudio/releases/latest). Use the complete portable ZIP for a movable copy. Updates opens the CyInstaller engine belonging to this copy. GitHub mode verifies release assets over HTTPS using SHA-256. Keep a backup of data when adopting a fresh managed copy.

The Windows setup and Linux `.run` suggest a folder named `CyTools_VideoStudio`. For a per-user install, the default is `%LOCALAPPDATA%\Programs\CyTools_VideoStudio` on Windows and `~/.local/opt/CyTools_VideoStudio` on Linux. The installer lets you choose another available directory you can write to. The `.deb` uses paths managed by APT and stores working data in the user's XDG data directory.

If a previous installation occupies the target or you want to move a managed installation, close the app and back up your settings and data outside the program folder. Use that installation's uninstaller, keep your data, then run setup in an available directory and restore the backup. Keep the `_cyinstall/` directory with a portable copy when moving it.

# CyTools VideoStudio

[First steps in the offline manual](app/Documentation/Documentation.html#/en/overview/getting-started). In the application, press **F1** for local help.

VideoStudio brings everyday video processing, AI generation workflows, stereo 3D and Gaussian scene tools into a CyUI desktop application. It also supports stereo layouts and VR projections. CyToolsCore exposes the same video operations to the desktop, CLI, SDK and MCP.

![VideoStudio on Windows showing the transcode form, job queue and frame comparison](assets/screenshots/windows-video.png)

## What you can do

- **Video and motion.** Probe and trim video, compare frames, resize mono or packed stereo footage, encode to H.264, HEVC or ProRes, and animate a still image with pan, zoom and easing.
- **ComfyUI and models.** Import editor graphs and bundles, and run them from VideoStudio using an existing local, network or private ComfyUI instance. Register models and libraries already on disk, or download weights on demand.
- **Video enhancement.** Apply RTX Video Super Resolution and DLSS Super Resolution to standard footage. Mono and flat projection are the defaults. The depth and stereo tools can generate stereo pairs and pack them for playback.
- **GPU restoration.** Run compression artifact reduction, model-based upscaling and edge enhancement as one job. Choose weights from disk or the optional downloads. The same restoration worker runs headlessly in [Google Colab](app/VideoStudio_Restoration.ipynb). See the [GPU restoration guide](app/GPU-Restoration.md).
- **Generation and Gaussian scenes.** Use MiniMax H3 for video and audio generation, and Gaussian tools for scene reconstruction and 3D preview. Optional model runtimes install through Components. See the [operation and validation details](app/README.md#operations-and-validation).

---

## Installation

For an extracted Windows package, install Python 3.11 x64, run `./app/install.ps1`, then open **CyTools_VideoStudio.exe**. For the Git source checkout, supply the CyToolsCore 0.14.2 wheel built for your platform.

~~~powershell
.\app\install.ps1 -CoreWheel 'C:\path\to\cytools_core-0.14.2-py3-none-win_amd64.whl'
~~~

Use **Components** to install FFmpeg, select your ComfyUI connection and manage model locations. The engines are built into VideoStudio. Model weights, CUDA and PyTorch packages download on demand. The Linux setup and launcher scripts are available for testing. See [installation and platform details](app/README.md#installation).

## Use from an AI client

Open **Components → Local MCP and SDK** and start the local MCP server. Copy the displayed address into your client. The technical guide covers MCP stdio, CLI commands, file inputs and artifact export. See the [CLI and MCP guide](app/README.md#sdk-cli-and-mcp).

---

## License

Copyright © 2026 Cyberalien. VideoStudio uses the [GNU Affero General Public License v3.0](LICENSE). Dependencies and model weights have their own terms. See the [component licenses](LICENCES) and the [runtime license inventory](app/licenses.json).

## Shared models with CyModelHub

CyToolsCore 0.14.2 registers the application's detected local models with CyModelHub
in the background at startup. The application can read verified compatible weights at
their shared paths. Use Options to inspect or refresh the catalogue, or use
`model_hub_sync_status` and `model_hub_sync` through CLI/MCP. Install CyModelHub separately.

Download reuse requires a matching SHA-256. Configure model storage on the server for remote ComfyUI connections.

[CyEIP local and remote engines](app/Docs/EnginePeer.md).
