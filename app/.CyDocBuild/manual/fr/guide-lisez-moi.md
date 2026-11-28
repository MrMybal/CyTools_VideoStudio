---
id: guide-lisez-moi
title: Guide pratique
description: Guide pratique · CyTools_VideoStudio
section: Guide
order: 20
previous: installation#start
next: troubleshooting#first-check
parent: overview
sourceRevision: c3b1542503cedc42
---

## Traiter une vidéo classique {#video}

Utilisez le découpage et le transcodage pour extraire un passage court, le redimensionner ou l’exporter en H.264, HEVC ou ProRes. Inspectez d’abord les caractéristiques de la source, puis comparez une image pour contrôler le résultat. Animez une image fixe par un panoramique, un zoom et un réglage d’accélération.

## Exécuter des workflows de génération et de 3D {#workflows}

Importez ou extrayez un workflow ComfyUI compatible, puis vérifiez les chemins de modèles et les valeurs modifiables avant de l’exécuter. MiniMax H3 et les outils de scènes gaussiennes ont leurs propres composants optionnels. Contrôlez la reconstruction dans l’aperçu avant de la conserver.

Pour RTX Video ou DLSS, ouvrez **Amélioration → RTX Video / DLSS**. Choisissez **Mono** et **Plane** pour une vidéo classique. Réservez les dispositions stéréo et les projections VR aux sources correspondantes.

## Restaurer et agrandir une vidéo {#restoration}

Installez un environnement PyTorch privé compatible dans **Composants → Restauration GPU**, ou sélectionnez un interpréteur qui contient PyTorch, TorchVision et les dépendances de restauration. Configurez FFmpeg et FFprobe, puis utilisez **Détecter les processeurs de restauration** avant de choisir **Restaurer et agrandir une vidéo**.

| Étape | Exemple | Utilisation |
| --- | --- | --- |
| Corriger la compression | SwinIR Color JPEG Q10 | Contrôlez les blocs et les halos sur un extrait court. |
| Agrandir | Real-ESRGAN General ×4 | Choisissez le facteur natif avec **scale=0**. Sans poids, un facteur supérieur à 1 utilise le bicubique. |
| Affiner | Restauration facultative en 1× et intensité de netteté | Examinez les mouvements et réduisez la netteté si les détails scintillent. |

Sélectionnez des poids compatibles sur disque ou téléchargez-les dans **Restauration GPU**. Les poids **.pt** et **.pth** nécessitent PyTorch 2.6 ou ultérieur. Choisissez le périphérique avec **device** et **gpu_index**. FP32, FP16 ou BF16 dépendent du modèle et du moteur PyTorch installé. Un GPU indisponible demandé explicitement provoque une erreur.

Les réglages automatiques dimensionnent les lots et les tuiles selon la mémoire libre. Si une allocation échoue, le moteur réduit le lot, puis les tuiles des modèles compatibles. Consultez le rapport JSON pour vérifier le périphérique, la précision, le débit et la mémoire mesurée. La restauration s’effectue image par image et peut scintiller. L’entrée est en SDR 8 bits. La sortie utilise une cadence constante et, si l’audio est activé, la première piste en AAC. NVENC nécessite également un FFmpeg compatible et un encodeur matériel disponible.

### Restaurer dans Colab {#colab}

Utilisez le fichier VideoStudio_Restoration.ipynb fourni, le ZIP de l’application et une session GPU. Indiquez la vidéo d’entrée et les poids. Le GPU dépend de l’attribution de la session. Choisissez un encodage logiciel H.264 ou HEVC si le périphérique attribué ne dispose pas d’un encodeur pris en charge.
