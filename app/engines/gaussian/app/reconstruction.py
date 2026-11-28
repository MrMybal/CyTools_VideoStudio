"""COLMAP poses and gsplat optimization; experimental quadratic-time deformation."""
from pathlib import Path
import json, math
import numpy as np
import cv2
from video_analysis import PipelineError,progress

def cameras(root, report, p):
    import pycolmap
    root=Path(root); database=root/'colmap.db'; sparse=root/'sparse'; sparse.mkdir(exist_ok=True)
    names=[f['name'] for f in report['selected_frames']]
    progress(root,17,'COLMAP feature extraction (CPU)')
    pycolmap.extract_features(str(database),str(root/'frames'),image_names=names,camera_mode=pycolmap.CameraMode.SINGLE,
        camera_model='PINHOLE',sift_options={'max_num_features':p['sfm_features'],'num_threads':p['cpu_threads']},device=pycolmap.Device.cpu)
    progress(root,22,'COLMAP sequential matching (CPU)')
    pycolmap.match_sequential(str(database),matching_options={'overlap':min(10,len(names)-1),'loop_detection':False},
        sift_options={'num_threads':p['cpu_threads']},device=pycolmap.Device.cpu)
    progress(root,27,'COLMAP triangulation and bundle adjustment')
    models=pycolmap.incremental_mapping(str(database),str(root/'frames'),str(sparse),options={'num_threads':p['cpu_threads'],'min_model_size':3})
    if not models: raise PipelineError('InsufficientParallax','COLMAP could not reconstruct cameras. Use a textured scene and translate the camera; pure rotation is insufficient.')
    rec=max(models.values(),key=lambda m:m.num_reg_images())
    fraction=rec.num_reg_images()/len(names)
    if fraction<p['min_registered_fraction'] or rec.num_points3D()<30:
        raise PipelineError('LowReconstructionConfidence',f'Only {rec.num_reg_images()}/{len(names)} camera poses and {rec.num_points3D()} points. Capture more overlapping views.')
    rec.write(str(root/'calibration')) if (root/'calibration').exists() else ((root/'calibration').mkdir(),rec.write(str(root/'calibration')))
    timing={f['name']:f['time_seconds'] for f in report['selected_frames']}
    views=[]
    for image in sorted(rec.images.values(),key=lambda x:x.name):
        camera=rec.cameras[image.camera_id]
        matrix=np.eye(4); matrix[:3]=image.cam_from_world().matrix()
        points=[]
        for point in image.points2D:
            if point.has_point3D():
                xyz=rec.points3D[point.point3D_id].xyz
                z=float((matrix[:3,:3]@xyz+matrix[:3,3])[2])
                if z>0: points.append([*point.xy.tolist(),z])
        views.append({'name':image.name,'world_to_camera':matrix.tolist(),'intrinsics':camera.calibration_matrix().tolist(),
            'width':camera.width,'height':camera.height,'time_seconds':timing[image.name],'sparse_depth':points})
    xyz=np.array([point.xyz for point in rec.points3D.values()],np.float32)
    rgb=np.array([point.color for point in rec.points3D.values()],np.float32)/255.
    errors=np.array([point.error for point in rec.points3D.values()])
    confidence={'registered_fraction':fraction,'registered_cameras':len(views),'sparse_points':len(xyz),'mean_reprojection_error_pixels':float(errors.mean()),
        'static_confidence':float(np.clip(fraction*math.exp(-errors.mean()/4),0,1)),
        'dynamic_confidence':None,'metric_scale_known':False,'camera_model':'PINHOLE (lens distortion unmodeled)'}
    (root/'cameras.json').write_text(json.dumps({'schemaVersion':1,'convention':'OpenCV world-to-camera; arbitrary SfM scale','frames':views,'confidence':confidence},indent=2),encoding='utf-8')
    return views,xyz,rgb,confidence

def align_depth(relative,views):
    """Fit relative inverse-depth affine scale to true SfM depths, per view."""
    depths=[]; valid=[]
    for prediction,view in zip(relative,views):
        h,w=prediction.shape; points=np.array(view['sparse_depth'])
        if len(points)<15: raise PipelineError('DepthAlignmentFailed','Too few sparse points to align temporal depth to SfM.')
        xy=np.clip(np.round(points[:,:2]).astype(int),[0,0],[w-1,h-1])
        x=prediction[xy[:,1],xy[:,0]]; y=1/points[:,2]
        design=np.column_stack([x,np.ones_like(x)]); keep=np.ones(len(x),bool)
        for _ in range(4):
            coefficients=np.linalg.lstsq(design[keep],y[keep],rcond=None)[0]
            residual=np.abs(design@coefficients-y); median=np.median(residual)
            keep=residual<max(1e-6,3*median)
            if keep.sum()<10: break
        if coefficients[0]<=0: raise PipelineError('DepthAlignmentFailed','Predicted inverse depth is inconsistent with triangulated geometry.')
        inv=prediction*coefficients[0]+coefficients[1]
        median_z=float(np.median(points[:,2])); good=(inv>1/(median_z*10)) & (inv<10/median_z)
        depths.append(np.where(good,1/np.maximum(inv,1e-8),0).astype(np.float32)); valid.append(float(good.mean()))
    return depths,valid

def train(root,report,p):
    import torch
    from gsplat import rasterization
    from scipy.spatial import cKDTree
    root=Path(root)
    if not torch.cuda.is_available(): raise PipelineError('MissingCUDA','gsplat reconstruction requires an NVIDIA CUDA GPU. Analysis runs on CPU.')
    torch.cuda.set_device(p['gpu_index']); device=torch.device('cuda',p['gpu_index'])
    torch.manual_seed(p['seed']); rng=np.random.default_rng(p['seed'])
    fixed = p['camera_mode']=='fixed' or (p['camera_mode']=='auto' and report['camera_motion_score']<.06)
    if fixed:
        from fixed_scene import prepare
        views,xyz,rgb,confidence,images,masks,depth_maps=prepare(root,report,p)
    else:
        if p['complete_unseen']:
            raise PipelineError('UnsupportedCombination','Unseen completion currently requires fixed-camera mode. Disable it for COLMAP reconstruction.')
        views,xyz,rgb,confidence=cameras(root,report,p)
        images=[cv2.cvtColor(cv2.imread(str(root/'frames'/v['name'])),cv2.COLOR_BGR2RGB) for v in views]
        masks=[cv2.imread(str(root/'frames'/(v['name']+'.mask.png')),0).astype(np.float32)/255 for v in views]
        depth_maps=None
    dynamic=(report['recommended_mode']=='dynamic' if p['scene_mode']=='auto' else p['scene_mode']=='dynamic')
    warning=list(report['warnings'])
    if fixed: warning.append(confidence['warning'])
    if dynamic and p['depth_mode']=='none':
        if p['fallback_static']:
            dynamic=False; warning.append('Dynamic mode unavailable without aligned dense depth. Explicit static fallback applied; motion is not reconstructed.')
        else: raise PipelineError('DynamicDepthRequired','Dynamic reconstruction requires Video Depth Anything or explicit static fallback.')
    if not fixed and p['depth_mode']=='video_depth_anything':
        from depth_adapter import infer
        progress(root,35,'Temporal depth inference')
        # Temporal network assumes uniform samples. The optimizer always uses original timestamps.
        relative=infer(images,report['fps'], 'cuda',p['depth_input_size'],p.get('depth_model_path') or None)
        depth_maps,valid=align_depth(relative,views)
        confidence['depth_valid_fraction']=valid
    progress(root,43,'Gaussian initialization')
    n=min(p['gaussian_count'],len(xyz)); ids=rng.choice(len(xyz),n,replace=False); xyz=xyz[ids]; rgb=rgb[ids]
    flags=np.zeros(len(xyz),np.float32); centers=np.zeros(len(xyz),np.float32)
    duration=max(v['time_seconds'] for v in views)-min(v['time_seconds'] for v in views)
    origin=min(v['time_seconds'] for v in views)
    normalized=[(v['time_seconds']-origin)/max(duration,1e-6) for v in views]
    if depth_maps is not None and len(xyz)<p['gaussian_count']:
        per_view=max(1,(p['gaussian_count']-len(xyz))//len(views))
        for k,(depth,view,img,mask) in enumerate(zip(depth_maps,views,images,masks)):
            yy,xx=np.where(depth>0)
            if not len(xx): continue
            probability=1.+9.*(mask[yy,xx]>.25) if dynamic else np.ones(len(xx))
            probability=probability/probability.sum()
            picks=rng.choice(len(xx),min(per_view,len(xx)),replace=False,p=probability); xx=xx[picks]; yy=yy[picks]
            rays=np.column_stack([xx,yy,np.ones(len(xx))])@np.linalg.inv(np.array(view['intrinsics'])).T
            local=rays*depth[yy,xx,None]; c2w=np.linalg.inv(view['world_to_camera'])
            world=local@c2w[:3,:3].T+c2w[:3,3]
            moving=(mask[yy,xx]>.25).astype(np.float32) if dynamic else np.zeros(len(xx),np.float32)
            xyz=np.concatenate([xyz,world]);rgb=np.concatenate([rgb,img[yy,xx]/255.])
            flags=np.concatenate([flags,moving]);centers=np.concatenate([centers,np.full(len(xx),normalized[k])])
    if len(xyz)<p['gaussian_count']:
        # Spatially local splits of real SfM points, not a depth billboarding fallback.
        count=p['gaussian_count']-len(xyz); picks=rng.choice(len(xyz),count)
        d=cKDTree(xyz).query(xyz,k=2)[0][:,1]; jitter=rng.normal(size=(count,3))*d[picks,None]*.2
        xyz=np.concatenate([xyz,xyz[picks]+jitter]);rgb=np.concatenate([rgb,rgb[picks]])
        flags=np.concatenate([flags,flags[picks]]);centers=np.concatenate([centers,centers[picks]])
    distances=cKDTree(xyz).query(xyz,k=4)[0][:,1:].mean(axis=1)
    scene_scale=max(float(np.quantile(np.linalg.norm(xyz-np.median(xyz,axis=0),axis=1),.8)),1e-3)
    distances=np.clip(distances,scene_scale*1e-5,scene_scale*.1)
    def tensor(x):return torch.tensor(x,dtype=torch.float32,device=device)
    n=len(xyz); sh=np.zeros((n,(p['sh_degree']+1)**2,3),np.float32);sh[:,0]=(rgb-.5)/.28209479177387814
    params=torch.nn.ParameterDict({
        'means':torch.nn.Parameter(tensor(xyz)), 'scales':torch.nn.Parameter(tensor(np.log(distances[:,None]*np.ones((n,3))))),
        'quats':torch.nn.Parameter(tensor(np.tile([1,0,0,0],(n,1)))), 'opacities':torch.nn.Parameter(tensor(np.full(n,-1.4))),
        'sh':torch.nn.Parameter(tensor(sh)), 'velocity':torch.nn.Parameter(tensor(np.zeros((n,3)))), 'acceleration':torch.nn.Parameter(tensor(np.zeros((n,3))))})
    rates={'means':p['position_lr']*scene_scale,'scales':.005,'quats':.001,'opacities':.05,'sh':.0025,'velocity':p['motion_lr']*scene_scale,'acceleration':p['motion_lr']*scene_scale*.25}
    optimizer=torch.optim.Adam([{'params':[param],'lr':rates[key]} for key,param in params.items()],eps=1e-15)
    movable=tensor(flags[:,None]);center=tensor(centers[:,None])
    targets=[tensor(img/255.) for img in images]; ks=[tensor(v['intrinsics'])[None] for v in views]; ws=[tensor(v['world_to_camera'])[None] for v in views]
    losses=[]; checkpoint=root/'outputs';checkpoint.mkdir(exist_ok=True)
    for step in range(p['training_iterations']):
        k=step%len(views); dt=normalized[k]-center
        means=params['means']+movable*(params['velocity']*dt+params['acceleration']*dt*dt) if dynamic else params['means']
        opacity=params['opacities'].sigmoid()
        if dynamic: opacity=opacity*torch.exp(-.5*(dt[:,0]/p['temporal_window'])**2*movable[:,0])
        render,alpha,_=rasterization(means,params['quats'],params['scales'].exp(),opacity,params['sh'],ws[k],ks[k],
            views[k]['width'],views[k]['height'],sh_degree=p['sh_degree'],packed=False,render_mode='RGB+ED' if depth_maps is not None else 'RGB')
        weights=torch.ones_like(targets[k][...,0])
        if not dynamic and p['background_static_priority']: weights=1-tensor(masks[k])*.95
        loss=((render[0,:,:,:3]-targets[k]).abs()*weights[...,None]).sum()/(weights.sum()*3).clamp_min(1)
        if depth_maps is not None:
            depth=tensor(depth_maps[k]); good=(depth>0)&(alpha[0,:,:,0]>.1)
            if good.any(): loss=loss+p['depth_weight']*((render[0,:,:,3][good]-depth[good]).abs()/depth[good].clamp_min(1e-5)).mean()
        if dynamic: loss=loss+p['motion_regularization']*((params['velocity']/scene_scale).square().mean()+(params['acceleration']/scene_scale).square().mean())
        if not torch.isfinite(loss): raise PipelineError('TrainingDiverged','Non-finite training loss; reduce learning rates or use a shorter, higher-quality shot.')
        loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            params['scales'].clamp_(math.log(scene_scale*1e-6),math.log(scene_scale*.3))
            params['quats'].copy_(torch.nn.functional.normalize(params['quats'],dim=-1))
        losses.append(float(loss.detach()))
        if step%10==0: progress(root,45+48*(step+1)/p['training_iterations'],f'Gaussian training {step+1}/{p["training_iterations"]}; loss {losses[-1]:.5f}')
    with torch.no_grad():
        arrays={key:value.cpu().numpy() for key,value in params.items()}
        arrays.update(movable=flags,time_center=centers)
        arrays['velocity']*=flags[:,None];arrays['acceleration']*=flags[:,None]
        if not all(np.isfinite(x).all() for x in arrays.values()):raise PipelineError('InvalidScene','Non-finite Gaussian parameters.')
        np.savez_compressed(checkpoint/'gaussians.npz',**arrays)
        cv2.imwrite(str(checkpoint/'training-preview.png'),cv2.cvtColor((render[0,:,:,:3].clamp(0,1).cpu().numpy()*255).astype(np.uint8),cv2.COLOR_RGB2BGR))
    if dynamic: warning.append('Experimental local quadratic deformation, not StreamSplat or 4DGaussians. Monocular hidden geometry and articulated motion are ambiguous; inspect the result.')
    confidence['dynamic_confidence']=None
    return arrays,views,{'mode':'dynamic-experimental' if dynamic else 'static','duration_seconds':duration,'time_origin_seconds':origin,
        'temporal_window':p['temporal_window'],'gaussian_count':n,'sh_degree':p['sh_degree'],'confidence':confidence,
        'warnings':warning,'loss_first':losses[0],'loss_last':losses[-1],'training_iterations':p['training_iterations'],
        'device':torch.cuda.get_device_name(p['gpu_index']),'processed_pixels':report['processed_pixels'],'scene_scale':scene_scale,
        'dynamic_gaussian_count':int(flags.sum()),'navigation_limits':'Only observed surfaces are constrained. SfM has arbitrary scale; no complete unseen geometry guarantee.'}
