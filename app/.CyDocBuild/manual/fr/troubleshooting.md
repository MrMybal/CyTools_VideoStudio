---
id: troubleshooting
title: Dépannage
description: Dépannage · CyTools_VideoStudio
section: Guide
order: 30
previous: guide-lisez-moi
next:
parent: overview
sourceRevision: 9681a1915a1f2c26
---

## Un composant vidéo ou un GPU manque {#first-check}

Vérifiez FFmpeg et FFprobe dans **Composants**. Pour la restauration GPU, utilisez **Détecter les processeurs de restauration** et vérifiez le build PyTorch sélectionné. Transcodez un extrait court avec un codec logiciel pour vérifier le décodage indépendamment de la restauration GPU.

## Lire le détail du traitement {#jobs}

Ouvrez le journal de l’application et lisez la première erreur du traitement. Réessayez avec une petite entrée locale. Vérifiez qu’un nouveau résultat apparaît et exportez les fichiers voulus.
