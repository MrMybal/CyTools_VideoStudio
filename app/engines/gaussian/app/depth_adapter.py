"""Pinned optional temporal-depth adapter. Model files never enter job outputs."""
from pathlib import Path
import hashlib, os, sys
import numpy as np
from video_analysis import PipelineError
ROOT=Path(__file__).resolve().parents[1]
REVISION='4f5ae23172ba60fd7bc11ef671cca678842c7072'
MODEL_REVISION='256875362cff76724b920335dfb4b29dd611f66e'
SHA256='13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609'
SIZE=116440756
MODELS=Path(os.getenv('VIDEOSTUDIO_GAUSSIAN_MODELS') or ROOT/'data/models')
WEIGHT=MODELS/'video-depth-anything-small/video_depth_anything_vits.pth'
SOURCE=ROOT/'runtime/sources/Video-Depth-Anything'

def state():
    return {'name':'Video Depth Anything Small','source':str(SOURCE),'weight':str(WEIGHT),
        'license':'Apache-2.0','sizeBytes':SIZE,'sha256':SHA256,
        'state':'AvailableForVerification' if WEIGHT.is_file() and WEIGHT.stat().st_size==SIZE and (SOURCE/'video_depth_anything/video_depth.py').is_file() else 'NotInstalled',
        'url':'https://huggingface.co/depth-anything/Video-Depth-Anything-Small'}

def infer(images, fps, device, input_size, model_path=None):
    import torch
    weight=Path(model_path) if model_path else WEIGHT
    if not weight.is_file() or not (SOURCE/'video_depth_anything/video_depth.py').is_file():
        raise PipelineError('MissingDepthModel','Install Video Depth Anything Small in Installation, or select depth=none for static reconstruction.')
    if model_path is None:
        with weight.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA256: raise PipelineError('CorruptModel','Depth weight checksum mismatch. Repair the model.')
    sys.path.insert(0,str(SOURCE))
    from video_depth_anything.video_depth import VideoDepthAnything
    model=VideoDepthAnything(encoder='vits',features=64,out_channels=[48,96,192,384])
    model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True)
    model=model.to(device).eval()
    try:
        depth,_=model.infer_video_depth(np.stack(images),fps,input_size=input_size,device=device,fp32=device=='cpu')
        if not np.isfinite(depth).all(): raise PipelineError('InvalidDepth','Depth model returned non-finite data.')
        return depth
    finally:
        del model
        if device=='cuda': torch.cuda.empty_cache()
