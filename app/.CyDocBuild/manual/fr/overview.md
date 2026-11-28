---
id: overview
title: CyTools_VideoStudio
description: Découpez, redimensionnez et encodez une vidéo, animez une image fixe ou traitez des séquences avec les fonctions optionnelles ComfyUI, restauration, stéréo et gaussiennes.
section: Guide
order: 0
previous:
next: installation#start
sourceRevision: 0055a0d9fb5b2bd2
---

Découpez, redimensionnez et encodez une vidéo, animez une image fixe ou traitez des séquences avec les fonctions optionnelles ComfyUI, restauration, stéréo et gaussiennes.

## Premiers pas {#getting-started}

```steps
{"items": [{"title": "Configurer FFmpeg", "body": "Ouvrez **Composants** et indiquez le dossier contenant FFmpeg et FFprobe ou installez le composant vidéo proposé.", "result": "Les deux exécutables sont disponibles dans le studio.", "troubleshooting": "Sélectionnez le dossier des exécutables et vérifiez-le de nouveau."}, {"title": "Préparer un court transcodage", "body": "Sélectionnez une vidéo locale, choisissez un passage court et réglez les dimensions et le codec de sortie.", "result": "Le formulaire affiche la sortie prévue avant le traitement.", "troubleshooting": "Pour une vidéo classique, gardez Mono et Plane si l’outil sélectionné propose ces réglages."}, {"title": "Contrôler le résultat", "body": "Lancez le transcodage et ouvrez le traitement terminé. Comparez une image et vérifiez la résolution.", "result": "La sortie indique ses dimensions réelles et vous pouvez conserver le fichier vidéo.", "troubleshooting": ""}]}
```

```diagram
{"type": "flow", "title": "Premier parcours", "description": "Visualisez les étapes qui précèdent le premier résultat.", "nodes": [{"id": "step-1", "label": "Configurer FFmpeg", "x": 0, "y": 0}, {"id": "step-2", "label": "Préparer un court transcodage", "x": 285, "y": 0}, {"id": "step-3", "label": "Contrôler le résultat", "x": 570, "y": 0}], "edges": [{"from": "step-1", "to": "step-2"}, {"from": "step-2", "to": "step-3"}]}
```

```image
{"id": "transcode-workspace", "src": "assets/transcode-workspace.png", "alt": "Formulaire de transcodage et comparaison d’images", "controls": "minimal"}
```

## Choisir une rubrique {#topics}

- [Installation et modèles](doc:installation)
- [Guide pratique](doc:guide-lisez-moi)
- [Dépannage](doc:troubleshooting)
- [Automatisation et API](doc:operations)
