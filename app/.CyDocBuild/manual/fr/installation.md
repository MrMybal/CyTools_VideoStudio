---
id: installation
title: Installation et modèles
description: Installation et modèles · CyTools_VideoStudio
section: Guide
order: 10
previous: overview#getting-started
next: guide-lisez-moi
parent: overview
sourceRevision: 3b62746388acf5cd
---

## Démarrer sous Windows {#start}

Décompressez l’application dans un dossier accessible en écriture, installez Python 3.11 x64, lancez une fois **app/install.ps1**, puis ouvrez **CyTools_VideoStudio.exe**. Depuis les sources, passez **-CoreWheel** avec le wheel CyToolsCore 0.14.2 adapté. Pour reconstruire le lanceur avec **app/build_launcher.ps1**, utilisez un terminal développeur Visual Studio x64.

Sous Linux, exécutez **sh app/install_linux.sh** avec le wheel Linux de CyToolsCore, puis **sh CyTools_VideoStudio.sh**. Ce parcours reste à valider.

### Installer et mettre à jour avec CyInstaller {#cyinstaller-releases}

Les installateurs Windows et Linux .run/.deb sont disponibles via [les releases GitHub](https://github.com/MrMybal/CyTools_VideoStudio/releases/latest). Le ZIP portable complet contient son moteur de mise à jour et fonctionne dans un dossier accessible en écriture. Ouvrez **Mises à jour** pour utiliser CyInstaller dans cette copie. Le moteur vérifie les téléchargements GitHub en HTTPS avec SHA-256. Le paquet Debian passe par APT et stocke les données de travail dans le dossier XDG de l’utilisateur. Pour le premier passage à CyInstaller, utilisez un dossier distinct et conservez une sauvegarde externe des données.

## Configurer les composants et les modèles {#models}

Dans **Composants**, indiquez FFmpeg et FFprobe et choisissez une connexion ComfyUI. Une instance externe utilise les modèles et nœuds de son serveur. Pour une instance ComfyUI privée, installez-la depuis son panneau, puis référencez les bibliothèques locales ou téléchargez les poids voulus.

Un CyModelHub installé séparément peut réutiliser les fichiers des modèles persistants locaux dont l’empreinte correspond. Consultez **Options → Modèles partagés** pour contrôler ou actualiser la synchronisation. Les poids et les moteurs sont téléchargés à la demande. Les projets, exports et journaux se trouvent dans **data/** et l’environnement privé dans **runtime/**.
