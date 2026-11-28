---
id: operations
title: Automatisation et API
description: Automatisation et API · CyTools_VideoStudio
section: Référence
order: 80
previous: guide-lisez-moi
next:
parent: overview
sourceRevision: e60d8130c7bce1a4
---

## Connecter un client local {#mcp}

Démarrez le service dans **Composants → MCP local et SDK**. Vous pouvez utiliser **probe_video**, **transcode_video**, **inspect_restoration_devices**, **restore_video_gpu** et **workflow_run_workflow**. Exportez les résultats voulus avant de fermer une tâche temporaire.

## Consulter le contrat {#cli}

Utilisez l’interpréteur Python privé pour consulter le schéma actif.

~~~powershell
.\runtime\python\Scripts\python.exe .\app\tool.py describe
~~~
