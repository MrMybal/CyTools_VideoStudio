"""Dense-time fixed-camera Gaussian sequence, retaining real source samples.
Every sample is volumetric Gaussian data, not a video texture or image billboard.
Independent frame fits do not establish persistent articulated correspondences.
"""
from pathlib import Path
import json,math
import numpy as np
from video_analysis import PipelineError,progress

def train_sequence(root,report,p):
    import torch
    from gsplat import rasterization
    from fixed_scene import prepare,rays
    if p['camera_mode']=='colmap' or (p['camera_mode']=='auto' and report['camera_motion_score']>=.06):
        raise PipelineError('SequenceCameraUnsupported','Dense temporal sequence currently requires a fixed camera. Moving-camera temporal reconstruction is not implemented.')
    if p['depth_mode']!='video_depth_anything':
        raise PipelineError('SequenceDepthRequired','Temporal Gaussian sequence requires temporal depth.')
    if not torch.cuda.is_available():raise PipelineError('MissingCUDA','Sequence fitting requires CUDA.')
    torch.cuda.set_device(p['gpu_index']);device=torch.device('cuda',p['gpu_index'])
    root=Path(root);views,_,_,confidence,images,masks,depths=prepare(root,report,p)
    count=len(report['selected_frames']);out=root/'outputs';out.mkdir(exist_ok=True)
    folder=out/'temporal';folder.mkdir(exist_ok=True)
    def pack(k,stride):
        view=views[k];h,w=depths[k].shape;ray,_=rays(w,h,p['assumed_fov_degrees'])
        yy,xx=np.mgrid[0:h:stride,0:w:stride];d=depths[k][yy,xx].reshape(-1)
        rays3=np.column_stack([xx.ravel(),yy.ravel(),np.ones(xx.size)])@np.linalg.inv(view['intrinsics']).T
        local=rays3*d[:,None];c2w=np.linalg.inv(view['world_to_camera'])
        xyz=local@c2w[:3,:3].T+c2w[:3,3]
        from scipy.spatial.transform import Rotation
        xyzw=Rotation.from_matrix(c2w[:3,:3]).as_quat()
        q=np.tile(xyzw[[3,0,1,2]],(len(d),1))
        radius=np.maximum(d*stride/float(view['intrinsics'][0][0])*.65,1e-5)
        scales=np.column_stack([radius,radius,radius*.15])
        color=images[k][yy,xx].reshape(-1,3)/255.
        return np.column_stack([xyz,scales,q,color,np.full(len(d),.95)]).astype('f4')
    # Shared generated surroundings; all observed pixels belong to the current timestamp.
    generated_pixels=sum(v['width']*v['height'] for v in views[count:])
    background_stride=max(1,math.ceil(math.sqrt(generated_pixels/max(1000,p['gaussian_count']//2))))
    surroundings=[pack(k,background_stride) for k in range(count,len(views))]
    background=np.concatenate(surroundings) if surroundings else np.zeros((0,14),'f4')
    stride=max(1,math.ceil(math.sqrt(views[0]['width']*views[0]['height']/p['gaussian_count'])))
    timeline=[];losses=[];first=None
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    for k in range(count):
        packed=pack(k,stride);view=views[k];means=tensor(packed[:,:3]);quats=tensor(packed[:,6:10])
        scales=torch.nn.Parameter(tensor(np.log(packed[:,3:6])))
        color=torch.nn.Parameter(tensor(packed[:,10:13]))
        opacity=torch.nn.Parameter(torch.full((len(packed),),2.9444,device=device))
        optimizer=torch.optim.Adam([{'params':[color],'lr':.025},{'params':[opacity],'lr':.04},{'params':[scales],'lr':.01}])
        target=tensor(images[k]/255.)
        for step in range(p['sequence_steps']):
            render,_,_=rasterization(means,quats,scales.exp(),opacity.sigmoid(),color,
                tensor(view['world_to_camera'])[None],tensor(view['intrinsics'])[None],
                view['width'],view['height'],packed=False)
            loss=(render[0]-target).abs().mean()
            if not torch.isfinite(loss):raise PipelineError('TrainingDiverged','Non-finite sequence frame fit.')
            loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():color.clamp_(0,1)
        with torch.no_grad():
            packed[:,3:6]=scales.exp().cpu().numpy()
            packed[:,10:13]=color.cpu().numpy();packed[:,13]=opacity.sigmoid().cpu().numpy()
        if not np.isfinite(packed).all():raise PipelineError('InvalidScene','Non-finite sequence data.')
        name=f'temporal/{k:06d}.bin';packed.astype('<f4').tofile(out/name)
        timeline.append({'data':name,'time_seconds':report['selected_frames'][k]['time_seconds'],'count':len(packed)})
        if first is None:first=np.concatenate([packed,background])
        if p['sequence_steps']:losses.append(float(loss.detach()))
        progress(root,40+53*(k+1)/count,f'Fit temporal Gaussian frame {k+1}/{count} at {report["sampled_fps"]:.2f} samples/s')
    n=len(first);zero=np.zeros((n,3),'f4')
    arrays={'means':first[:,:3],'scales':np.log(first[:,3:6]),'quats':first[:,6:10],
        'sh':((first[:,10:13]-.5)/.28209479177387814)[:,None,:],
        'opacities':np.log(np.clip(first[:,13],1e-6,1-1e-6)/(1-np.clip(first[:,13],1e-6,1-1e-6))),
        'velocity':zero,'acceleration':zero.copy(),'time_center':np.zeros(n,'f4'),'movable':np.zeros(n,'f4')}
    np.savez_compressed(out/'gaussians.npz',**arrays)
    warnings=list(report['warnings'])+[confidence['warning'],
        'Per-frame inferred 3D Gaussians; no persistent articulated tracking or faithful hidden body geometry. Fixed-camera mode only. PLY/NPZ are first-frame snapshots; keep the temporal directory.',
        'Temporal sequence requires the native player; legacy browser/Quest temporal playback is unavailable.']
    metadata={'mode':'temporal-sequence','duration_seconds':report['duration_seconds'],'time_origin_seconds':0,
        'temporal_window':0,'gaussian_count':n,'sh_degree':0,'confidence':confidence,'warnings':warnings,
        'training_iterations':p['sequence_steps']*count,'loss_first':losses[0] if losses else None,'loss_last':losses[-1] if losses else None,
        'device':torch.cuda.get_device_name(p['gpu_index']),'processed_pixels':report['processed_pixels'],'scene_scale':p['assumed_scene_depth'],
        'dynamic_gaussian_count':timeline[0]['count'],'sequence':{'version':1,'stride_float32':14,'fps':report['sampled_fps'],
        'background_offset':timeline[0]['count'],'frames':timeline,'interpolation':'none; original sample timing'},
        'navigation_limits':'Estimated depth and generated surroundings, not measured complete geometry.'}
    return arrays,views,metadata
