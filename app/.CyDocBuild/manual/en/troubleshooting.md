---
id: troubleshooting
title: Troubleshooting
description: Troubleshooting · CyTools_VideoStudio
section: Guide
order: 30
previous: guide-lisez-moi
next:
parent: overview
revision: 9681a1915a1f2c26
---

## The job reports a missing video component or GPU {#first-check}

Check FFmpeg and FFprobe in **Components**. For GPU restoration, use **Detect restoration devices** and check the chosen PyTorch build. Transcode a short clip with a software codec to verify decoding separately from GPU restoration.

## Read the job details {#jobs}

Open the application log and read the first error for the failed job. Retry with a small local input. Verify that a new result appears and export the files you need.
