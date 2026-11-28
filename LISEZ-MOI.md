# CyTools VideoStudio

[Premiers pas dans le manuel hors ligne](app/Documentation/Documentation.html#/fr/overview/getting-started). Dans l’application, appuyez sur **F1** pour ouvrir l’aide locale.

Studio vidéo pour la génération IA, les workflows ComfyUI, le motion design, l’amélioration RTX/DLSS, la stéréo 3D et les gaussiennes. L’application repose sur CyToolsCore et expose ses opérations via MCP, SDK et CLI.

VideoStudio est distribué sous [GNU AGPL v3](LICENSE) (`AGPL-3.0-only`). Copyright © 2026 Cyberalien.

Décompressez le ZIP dans un dossier accessible en écriture. Depuis PowerShell, lancez une fois
`./app/install.ps1` avec Python 3.11 x64 installé, puis démarrez `CyTools_VideoStudio.exe`.
Dans un checkout source, passez `-CoreWheel` avec le wheel CyToolsCore 0.14.2 approprié.
Pour construire le lanceur à partir de ses sources, exécutez `app/build_launcher.ps1`
depuis un terminal développeur Visual Studio x64.

Dans **Options**, sélectionnez **Français** si vous le souhaitez. Dans **Composants**, indiquez
le dossier des exécutables FFmpeg ou installez-les depuis **Moteurs vidéo**, puis choisissez
votre connexion ComfyUI. Pour faire fonctionner des modèles dans une instance ComfyUI privée du studio,
installez cette instance depuis son panneau puis référencez les fichiers ou bibliothèques de modèles
déjà présents. Vous pouvez télécharger les poids séparément depuis le même onglet.

Pour corriger les artefacts de compression et agrandir une vidéo, installez le moteur optionnel
dans **Composants → Restauration GPU**, puis ouvrez **Amélioration → Restaurer et agrandir une vidéo**.
Le [guide GPU](app/GPU-Restoration.md) couvre le choix du GPU, les modèles et Google Colab.

Pour appliquer RTX Video ou DLSS à une vidéo classique, ouvrez **Amélioration → RTX Video / DLSS**.
Laissez la disposition sur **Mono** et la projection sur **Plane**, les deux valeurs par défaut.
Les dispositions stéréo et les projections VR se choisissent selon la source.

Les résultats, configurations et journaux du studio résident dans `data/`. Le Python privé,
les composants téléchargés et les mises à jour résident dans `runtime/`.

Sous Linux, installez le wheel Linux de CyToolsCore via `sh app/install_linux.sh`, puis lancez
`sh CyTools_VideoStudio.sh`. Le parcours Linux reste à valider.

Les opérations, exemples SDK/CLI/MCP et restrictions de plateforme sont dans
[le guide technique](app/README.md). Pour l’état des fonctionnalités, consultez
[le README français](README.fr.md) et [le rapport de validation](app/Validation.md).

## Modèles partagés avec CyModelHub

Installez [CyModelHub](https://github.com/MrMybal/CyModelHub) séparément pour partager
les modèles sur cet ordinateur. Au démarrage, l’application enregistre les modèles
persistants qu’elle détecte. Un modèle compatible et vérifié peut être utilisé à son
emplacement actuel. Ouvrez **Options → Modèles partagés** pour consulter la dernière
synchronisation, voir les erreurs ou actualiser le catalogue. Les modèles existants
restent utilisables si le Hub est indisponible.

Dans la CLI ou via MCP, utilisez `model_hub_sync_status` pour consulter le résultat,
`model_hub_sync` pour actualiser et `model_hub_check` pour vérifier la disponibilité
et l’intégrité d’un modèle.

La réutilisation des fichiers téléchargés exige un SHA-256 correspondant. Pour une connexion ComfyUI distante, configurez les modèles sur le serveur.

[Moteurs locaux et distants CyEIP](app/Docs/EnginePeer.fr.md).
