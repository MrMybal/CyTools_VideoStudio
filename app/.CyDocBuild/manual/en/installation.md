---
id: installation
title: Installation and models
description: Installation and models · CyTools_VideoStudio
section: Guide
order: 10
previous: overview#getting-started
next: guide-lisez-moi
parent: overview
revision: 3b62746388acf5cd
---

## Start on Windows {#start}

Extract the application to a writable folder, install Python 3.11 x64, run **app/install.ps1** once and open **CyTools_VideoStudio.exe**. For a source checkout, pass **-CoreWheel** with the appropriate CyToolsCore 0.14.2 wheel. Use a Visual Studio x64 developer shell to rebuild the launcher with **app/build_launcher.ps1**.

For Linux, run **sh app/install_linux.sh** with the Linux CyToolsCore wheel, then **sh CyTools_VideoStudio.sh**. The Linux path still requires validation.

### Install and update with CyInstaller {#cyinstaller-releases}

Get the Windows setup or the Linux .run/.deb from [GitHub Releases](https://github.com/MrMybal/CyTools_VideoStudio/releases/latest). The complete portable ZIP contains its own updater and runs from a writable folder. Open **Updates** to use that copy’s local CyInstaller engine. It verifies GitHub downloads over HTTPS with SHA-256. The Debian package uses APT and keeps this Tool’s working data in the user’s XDG data directory. Use a separate directory for the first installation when replacing a release published before CyInstaller and keep an external backup of data.

## Configure components and models {#models}

In **Components**, set FFmpeg and FFprobe and choose a ComfyUI connection. An external instance uses the models and nodes installed on that server. For a private ComfyUI instance, install it from its own panel, then reference existing local libraries or download the requested weights.

For local persistent models, an independently installed CyModelHub can reuse exact verified files. See **Options → Shared models** for sync status and refresh. Model weights and runtimes are downloaded as needed. Projects, exports and logs live under **data/** and the private runtime lives under **runtime/**.
