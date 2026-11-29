<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="app/Documentation/Documentation.html#/fr/overview/getting-started">Manuel hors ligne</a><br>
      <a href="LISEZ-MOI.md">Guide de démarrage</a><br>
      <a href="app/Validation.md">Validation</a><br>
      <a href="README.md">English</a>
    </td>
    <td width="400" align="center" valign="middle"></td>
    <td width="300" align="right" valign="top">
      <a href="LICENSE"><strong>AGPL-3.0-only</strong></a><br>
      <strong>0.3.0 · En développement</strong><br>
      <sub>Windows x64 · Linux x64</sub>
    </td>
  </tr>
</table>

## Releases CyInstaller

Consultez les [releases GitHub](https://github.com/MrMybal/CyTools_VideoStudio/releases/latest) pour le setup Windows et les paquets Linux. Utilisez le ZIP portable complet pour déplacer le Tool. Ouvrez Mises à jour pour démarrer le moteur CyInstaller de cette copie. Le mode GitHub vérifie les fichiers en HTTPS avec SHA-256. Sauvegardez data avant de migrer vers une nouvelle copie gérée.

Le setup Windows et le fichier Linux `.run` proposent un dossier nommé `CyTools_VideoStudio`. En installation personnelle, le chemin proposé est `%LOCALAPPDATA%\Programs\CyTools_VideoStudio` sous Windows et `~/.local/opt/CyTools_VideoStudio` sous Linux. L’assistant permet de choisir un autre dossier disponible et accessible en écriture. Le paquet `.deb` utilise les chemins gérés par APT et stocke les données de travail dans le dossier XDG de l’utilisateur.

Si une ancienne installation occupe le dossier voulu ou si vous souhaitez déplacer une installation gérée, fermez l’application et sauvegardez vos données et réglages hors du dossier du programme. Utilisez le désinstalleur de cette installation en conservant les données, puis lancez le setup dans un dossier disponible et restaurez la sauvegarde. Conservez le dossier `_cyinstall/` avec sa copie portable quand vous la déplacez.

# CyTools VideoStudio

[Premiers pas dans le manuel hors ligne](app/Documentation/Documentation.html#/fr/overview/getting-started). Dans l’application, appuyez sur **F1** pour ouvrir l’aide locale.

VideoStudio regroupe le traitement vidéo classique, la génération IA, la stéréo 3D et les outils de scènes gaussiennes dans une interface CyUI. Il prend aussi en charge les dispositions stéréo et les projections VR. CyToolsCore expose les mêmes opérations dans l’application, le CLI, le SDK et le MCP.

![Onglet Composants de VideoStudio en français, avec la connexion ComfyUI et les emplacements des modèles](assets/screenshots/windows-components-fr.png)

## Ce que tu peux faire

- **Vidéo et animation.** Inspecter et découper une vidéo, comparer des images, redimensionner un flux mono ou stéréo, encoder en H.264, HEVC ou ProRes et animer une image fixe avec panoramique, zoom et interpolation.
- **ComfyUI et modèles.** Importer des graphes et des bundles dans VideoStudio, puis les exécuter sur une instance locale existante, un serveur réseau ou une instance privée. Les modèles et bibliothèques existants peuvent être référencés à leur emplacement. Les poids sont téléchargeables à la demande.
- **Amélioration vidéo.** Appliquer RTX Video Super Resolution et DLSS Super Resolution aux vidéos classiques. Les réglages par défaut sont Mono et Plane. Les outils de profondeur et de stéréo servent à générer et à assembler des paires de vues.
- **Restauration GPU.** Corriger les artefacts de compression, agrandir et affiner la vidéo dans une seule tâche. Les modèles existants ou téléchargés restent à leur emplacement. Le même moteur tourne sans interface dans le [notebook Google Colab](app/VideoStudio_Restoration.ipynb). Voir le [guide de restauration GPU](app/GPU-Restoration.md).
- **Génération et scènes gaussiennes.** Générer de la vidéo et de l’audio avec MiniMax H3, analyser un clip et ouvrir les scènes gaussiennes dans la visionneuse 3D. Les dépendances de calcul et les poids s’installent depuis Composants. Voir le [détail des opérations et des essais](app/README.md#operations-and-validation).

---

## Installation

Depuis un paquet Windows décompressé, installe Python 3.11 x64, lance `./app/install.ps1`, puis ouvre **CyTools_VideoStudio.exe**. Depuis les sources Git, indique le wheel CyToolsCore 0.14.2 compilé pour ta plateforme.

~~~powershell
.\app\install.ps1 -CoreWheel 'C:\chemin\vers\cytools_core-0.14.2-py3-none-win_amd64.whl'
~~~

Dans **Options**, sélectionne **Français**. Ouvre **Composants** pour installer ou sélectionner FFmpeg, choisir une connexion ComfyUI et régler les emplacements de modèles. Les moteurs font partie de VideoStudio. Les poids et les bibliothèques CUDA ou PyTorch se téléchargent à la demande. Les scripts Linux sont disponibles pour les essais. Voir le [guide de démarrage](LISEZ-MOI.md).

## Utilisation par une IA

Dans **Composants → MCP et SDK locaux**, démarre le serveur puis copie l’adresse MCP affichée dans ton client. Le guide technique couvre MCP stdio, les commandes CLI, les entrées locales et l’export des résultats. Voir le [guide CLI et MCP](app/README.md#sdk-cli-and-mcp).

---

## Licence

Copyright © 2026 Cyberalien. VideoStudio utilise la [GNU Affero General Public License v3.0](LICENSE). Les dépendances et les poids conservent leurs conditions. Voir les [licences des composants](LICENCES) et [l’inventaire des licences](app/licenses.json).

## Modèles partagés avec CyModelHub

Avec CyToolsCore 0.14.2, l’application enregistre ses modèles locaux dans le catalogue
CyModelHub en arrière-plan à l’ouverture. Elle réutilise les chemins partagés des modèles
compatibles qu’elle peut vérifier. L’onglet Options affiche le statut et permet de relancer
la synchronisation. Le service CyModelHub s’installe séparément.

La réutilisation des fichiers téléchargés nécessite leur SHA-256. Sur un serveur ComfyUI distant, configurez les modèles sur le serveur.

[Moteurs locaux et distants CyEIP](app/Docs/EnginePeer.fr.md).
