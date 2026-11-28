---
id: operations
title: Automation and API
description: Automation and API · CyTools_VideoStudio
section: Reference
order: 80
previous: guide-lisez-moi
next:
parent: overview
revision: e60d8130c7bce1a4
---

## Connect a local client {#mcp}

Use **Components → Local MCP and SDK** to start the local service. Typical operations are **probe_video**, **transcode_video**, **inspect_restoration_devices**, **restore_video_gpu** and **workflow_run_workflow**. Export wanted results before closing a temporary task.

## Inspect the contract {#cli}

Use the bundled Python interpreter to inspect the active schema.

~~~powershell
.\runtime\python\Scripts\python.exe .\app\tool.py describe
~~~
