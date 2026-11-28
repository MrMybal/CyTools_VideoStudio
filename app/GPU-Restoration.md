# Restaurer et agrandir une vidéo sur GPU

Dans VideoStudio, ouvre **Composants → Restauration GPU**, puis installe l’environnement privé avec le build PyTorch adapté à ta machine. Tu peux aussi fournir le chemin d’un interpréteur existant qui contient PyTorch, TorchVision et les dépendances de `requirements-restoration.txt`. Configure FFmpeg et FFprobe dans **Composants**.

Dans **Amélioration → Détecter les processeurs de restauration**, vérifie quel GPU le moteur voit et sa mémoire disponible. Dans **Restaurer et agrandir une vidéo**, choisis la vidéo puis les étapes à appliquer.

| Étape | Modèle ou réglage |
| --- | --- |
| Corriger les artefacts avant l’agrandissement | Un modèle ×1 comme **SwinIR Color JPEG Q10** pour atténuer les blocs et halos. Ce modèle a été entraîné sur des artefacts JPEG. Teste un extrait pour juger le résultat sur ton codec. |
| Agrandir | Un modèle ×2 à ×4, par exemple **Real-ESRGAN General ×4**. Avec `scale=0`, le moteur suit le facteur natif du modèle. Sans poids, un facteur supérieur à 1 utilise le bicubique. |
| Affiner | Un modèle de restauration ×1 facultatif, puis un renforcement des contours contrôlé par `detail_strength`. |

Les poids officiels se téléchargent à la demande dans **Restauration GPU**. Tu peux aussi choisir des fichiers `.safetensors`, `.pth` et `.pt` compatibles déjà stockés sur un autre disque ou dans le dossier ComfyUI. Les modèles sont chargés depuis leur emplacement. Les fichiers `.pth` et `.pt` exigent PyTorch 2.6 ou ultérieur. [SwinIR et ses poids](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0) · [Real-ESRGAN et ses poids](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) · [Architectures Spandrel](https://github.com/chaiNNer-org/spandrel)

## Calcul et mémoire

`device` et `gpu_index` désignent le périphérique. `precision` permet de choisir FP32, FP16 ou BF16 selon le modèle et le GPU. Le moteur reconnaît CUDA, ROCm, XPU, MPS et le CPU selon le build PyTorch installé. `auto` sélectionne un accélérateur disponible. Demander un GPU explicitement fait échouer le job si ce GPU est indisponible. [Périphériques PyTorch](https://docs.pytorch.org/docs/stable/tensor_attributes.html) · [ROCm dans PyTorch](https://docs.pytorch.org/docs/stable/notes/hip.html)

La vidéo est lue par lots. Avec `batch_size=0` et `tile_size=0`, leurs dimensions dépendent de la mémoire actuellement libre, de la résolution et des modèles. `vram_fraction` règle la part utilisable. Si une allocation échoue, le moteur réduit le lot puis les tuiles des modèles compatibles. Le rapport JSON indique le GPU, les modèles, la précision effective, le débit, le plus grand lot traité et le pic de mémoire allouée lorsque PyTorch le mesure.

La chaîne travaille image par image et peut laisser des scintillements. Elle accepte la vidéo SDR 8 bits et normalise la sortie à une cadence constante. L’option audio conserve la première piste en AAC. H.264, HEVC et ProRes logiciels fonctionnent indépendamment du calcul GPU. NVENC exige un encodeur matériel compatible et un build FFmpeg qui l’expose.

## Google Colab

Importe le [notebook de restauration](VideoStudio_Restoration.ipynb) dans Colab et sélectionne un runtime GPU. Donne-lui le ZIP VideoStudio, puis le chemin de la vidéo et de tes modèles. Le notebook exécute le moteur de restauration dans la session Colab, en mode autonome. Pour un fichier volumineux, indique un chemin dans le stockage de la session ou dans ton Drive.

Si Colab attribue une A100 80 Go, `device=cuda` utilise ce GPU et règle les tailles de lot et de tuiles selon la mémoire libre. Choisis H.264 ou HEVC logiciel pour la sortie. [Disponibilité des GPU Colab](https://research.google.com/colaboratory/faq.html) · [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/)

## CLI et MCP

Utilise `inspect_restoration_devices` puis `restore_video_gpu`. Le [manifeste](CyTool.json) liste les paramètres et les sorties. Exporte les fichiers avant de terminer une session MCP temporaire.

~~~powershell
$python = '.\runtime\python\Scripts\python.exe'
& $python .\app\tool.py describe-operation restore_video_gpu
& $python .\app\tool.py invoke inspect_restoration_devices
& $python .\app\tool.py invoke restore_video_gpu --params-file .\restoration.json --export-dir D:\Exports --timeout 3600
~~~

Exemple pour tester les 48 premières images.

~~~json
{
  "source": "D:/Videos/source.mp4",
  "artifact_model": "D:/AI/models/006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg10.pth",
  "upscale_model": "D:/AI/models/realesr-general-x4v3.pth",
  "device": "cuda",
  "scale": 0,
  "batch_size": 0,
  "tile_size": 0,
  "frame_limit": 48
}
~~~
