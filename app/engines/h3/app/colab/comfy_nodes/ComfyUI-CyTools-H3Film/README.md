# ComfyUI-CyTools-H3Film

ComfyUI nodes for multi-segment **MiniMax H3** films, part of CyTools_MiniMaxH3.

| Node | What it does |
|---|---|
| **CyTools H3 Film Plan** (`CyH3FilmPlan`) | Reads a `film.json` written by CyTools Storyboard (format `cytools-h3-film`: a Timeline Director timeline, one window per panel) from the ComfyUI input folder, or inline JSON, and outputs a Timeline Director plan. The windows are validated by Timeline Director's own planner code. |
| | Each reference video marked `cytoolsSegment: k` stays in segment k (Timeline Director alone would use it in every segment and force frames from it into the others). `inspect_media` decodes every picture, video and sound in the report. The Segment Plan output is the per-segment plan: use it with this pack's sampler or with Timeline Director's Finite Segment Sampler. |
| **CyTools H3 Film Sampler (disk)** (`CyH3FilmSampler`) | Samples the film one segment at a time and writes each one to disk (FFV1 video + PCM audio + the latent), then assembles `film_lossless.mkv` and `film.mp4`. Memory stays at one segment. |

The sampler keeps every finished segment with a fingerprint of everything it depends on
(its plan, prompt, pictures by content, overlap, seed, the engine graph upstream: model
files, LoRA, steps...). A new run of the same `film_name` reuses the longest unchanged
prefix of finished segments:

- an interrupted film resumes after the last finished segment;
- editing segment 5 (prompt, picture, seed) re-samples segments 5 onwards only, because
  continuity makes every segment depend on the previous ones;
- `segment_seeds` (`"3:1234, 5:99"`) gives some segments another take.

Continuity between segments is Timeline Director's: the overlap frames of a segment are
the previous segment's latent tail (Drift-Control masking), audio continues with a soft
release, and SelfLift two-stage sampling carries both resolutions.

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector.git
git -C ComfyUI-MiniMaxH3-TimelineDirector checkout a81f13b8af4a162467cec4dc377f40b7354d7ffc
# copy this folder next to it as ComfyUI-CyTools-H3Film
```

Needs a ComfyUI with native MiniMax H3 nodes (tested with v0.37.0) and FFmpeg on PATH (or
the `imageio-ffmpeg` package). The film sampler calls private functions of Timeline
Director; it checks them at run time and names the commit to install when they changed.

Models (not included): a MiniMax H3 Ref2VA-capable transformer (for example
`minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot.safetensors` from
MATLOWAI/minimax-h3-fused-turbo-int8-convrot, 8 steps), the Qwen3-VL MiniMax text encoder,
the H3 video and audio VAEs (Comfy-Org/MiniMax-H3) and, for two-stage sampling, an H3 latent
upscaler in `models/latent_upscale_models/` (LBH-123-AI/Minimax_h3_latent_Upscaler). The H3
weights and their merges follow the MiniMax H3 Community License.

## Licence

GPL-3.0 (it builds on Timeline Director, GPL-3.0). The segment storage and assembly are
adapted from the H3DiskSampler written for this project's Colab notebooks.

## Tests

`python tests/test_film_runner.py` with ComfyUI's Python (torch, numpy) and FFmpeg: exact
frame and audio assembly, reuse, resume after an interruption, per-segment seeds, latent
storage without pickle. No GPU and no model are used; a real H3 run is not part of them.
