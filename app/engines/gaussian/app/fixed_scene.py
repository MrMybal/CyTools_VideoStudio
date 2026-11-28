"""Experimental fixed-camera completion. All inferred geometry is labeled as such."""
from pathlib import Path
import json,math
import cv2,numpy as np
from video_analysis import PipelineError,progress

def rays(width,height,fov):
    focal=.5*width/math.tan(math.radians(fov)*.5)
    k=np.array([[focal,0,width*.5],[0,focal,height*.5],[0,0,1]],np.float32)
    yy,xx=np.mgrid[:height,:width]
    ray=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(k).T
    return ray,k

def relative_to_depth(value,median_depth):
    # Learned relative inverse-depth cannot yield measured metric scale.
    low,high=np.quantile(value,[.02,.98]);inverse=np.clip((value-low)/max(high-low,1e-6),0,1)
    result=1/(.15+inverse)
    return (result*(median_depth/np.median(result))).astype(np.float32)

def prepare(root,report,p):
    import torch
    from depth_adapter import infer
    from install_models import INPAINT
    from PIL import Image
    root=Path(root); progress(root,18,'Infer fixed-camera temporal depth')
    records=report['selected_frames']
    images=[cv2.cvtColor(cv2.imread(str(root/'frames'/v['name'])),cv2.COLOR_BGR2RGB) for v in records]
    if not images:raise PipelineError('NoFrames','No usable frames were selected.')
    raw=infer(images,report.get('sampled_fps',report['fps']),'cuda',p['depth_input_size'],p.get('depth_model_path') or None)
    # A single clip-wide normalization preserves the temporal model's relative scale.
    low,high=np.quantile(raw,[.02,.98]);inv=np.clip((raw-low)/max(high-low,1e-6),0,1)
    depth=1/(.15+inv);depth*=p['assumed_scene_depth']/np.median(depth)
    h,w=images[0].shape[:2];ray,k=rays(w,h,p['assumed_fov_degrees'])
    views=[]
    for record in records:
        views.append({'name':record['name'],'world_to_camera':np.eye(4).tolist(),'intrinsics':k.tolist(),
            'width':w,'height':h,'time_seconds':record['time_seconds'],'sparse_depth':[],'provenance':'observed image; inferred depth; assumed fixed camera'})
    depth_maps=list(depth.astype(np.float32)); masks=[]
    background=np.median(np.stack(images),axis=0).astype(np.uint8)
    difference=np.max(np.abs(np.stack(images).astype(np.float32)-background),axis=-1)
    for delta in difference:
        mask=(delta>p['fixed_motion_threshold']).astype(np.uint8)*255
        masks.append(cv2.dilate(mask,np.ones((7,7),np.uint8)).astype(np.float32)/255)
    if p['complete_unseen']:
        if not (INPAINT/'verified.json').is_file():raise PipelineError('MissingCompletionModel','Install the local inpainting model in Installation to generate unseen regions.')
        progress(root,25,'Generate unseen panorama (hypothesis)')
        from diffusers import StableDiffusionInpaintPipeline
        pipe=StableDiffusionInpaintPipeline.from_pretrained(INPAINT,torch_dtype=torch.float16,variant='fp16',local_files_only=True).to('cuda')
        # Cylindrical angular canvas with exact perspective projection of observed image.
        pw,ph=1024,512; yy,xx=np.mgrid[:ph,:pw];yaw=(xx/pw-.5)*2*np.pi;pitch=(yy/ph-.5)*np.pi
        directions=np.stack([np.sin(yaw)*np.cos(pitch),np.sin(pitch),np.cos(yaw)*np.cos(pitch)],-1)
        projection=directions@k.T;z=projection[...,2]
        u=projection[...,0]/np.maximum(z,1e-8);v=projection[...,1]/np.maximum(z,1e-8)
        known=(z>0)&(u>=1)&(u<w-1)&(v>=1)&(v<h-1)
        observed=cv2.remap(background,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        fill=np.full_like(observed,127);fill[known]=observed[known]
        result=pipe(prompt=p['completion_prompt'],negative_prompt='text, watermark, distorted architecture, duplicate people, fisheye',
            image=Image.fromarray(fill),mask_image=Image.fromarray((~known).astype(np.uint8)*255),
            height=ph,width=pw,num_inference_steps=p['completion_steps'],guidance_scale=p['completion_guidance'],
            generator=torch.Generator('cuda').manual_seed(p['seed'])).images[0]
        panorama=np.array(result);panorama[known]=observed[known]
        del pipe;torch.cuda.empty_cache()
        cv2.imwrite(str(root/'generated-panorama.png'),cv2.cvtColor(panorama,cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(root/'observed-panorama-mask.png'),known.astype(np.uint8)*255)
        # Turn completed appearance into bounded Gaussian geometry using predicted depth.
        size=p['completion_view_resolution'];cray,ck=rays(size,size,95)
        from scipy.spatial.transform import Rotation
        rotations=[Rotation.from_euler('y',angle,degrees=True).as_matrix() for angle in (60,120,180,240,300)]
        rotations += [Rotation.from_euler('x',angle,degrees=True).as_matrix() for angle in (-75,75)]
        for index,rotation in enumerate(rotations):
            world=cray@rotation.T; world/=np.linalg.norm(world,axis=-1,keepdims=True)
            px=(np.arctan2(world[...,0],world[...,2])/(2*np.pi)+.5)*pw
            py=(np.arcsin(np.clip(world[...,1],-1,1))/np.pi+.5)*ph
            image=cv2.remap(panorama,px.astype(np.float32),py.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
            prediction=infer([image],1,'cuda',p['depth_input_size'],p.get('depth_model_path') or None)[0]
            d=relative_to_depth(prediction,p['assumed_scene_depth'])
            # Preserve clip coordinates: all virtual cameras share the assumed origin.
            name=f'generated-{index:02d}.png';cv2.imwrite(str(root/'frames'/name),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(root/'frames'/(name+'.mask.png')),np.zeros((size,size),np.uint8))
            matrix=np.eye(4);matrix[:3,:3]=rotation.T
            views.append({'name':name,'world_to_camera':matrix.tolist(),'intrinsics':ck.tolist(),'width':size,'height':size,
                'time_seconds':records[len(records)//2]['time_seconds'],'sparse_depth':[],'provenance':'generated unseen appearance; independently inferred depth'})
            images.append(image);depth_maps.append(d);masks.append(np.zeros((size,size),np.float32))
            progress(root,30+index,'Infer geometry for generated view')
    # Start from measured pixels with inferred depth, never advertise these as SfM points.
    stride=max(1,int(math.sqrt(w*h/max(1000,p['gaussian_count']//4))))
    xyz=(ray*depth_maps[0][...,None])[::stride,::stride].reshape(-1,3)
    rgb=images[0][::stride,::stride].reshape(-1,3)/255.
    visible=(masks[0][::stride,::stride].reshape(-1)<.25)
    if visible.sum()>30: xyz=xyz[visible];rgb=rgb[visible]
    confidence={'registered_fraction':None,'registered_cameras':0,'sparse_points':0,'static_confidence':None,'dynamic_confidence':None,
        'metric_scale_known':False,'camera_model':'ASSUMED fixed PINHOLE','assumed_fov_degrees':p['assumed_fov_degrees'],
        'assumed_median_depth':p['assumed_scene_depth'],'generated_unseen':p['complete_unseen'],
        'warning':'Geometry is a learned hypothesis. Unseen views are invented. Independent generated-view depth may have seams.'}
    (root/'cameras.json').write_text(json.dumps({'schemaVersion':1,'frames':views,'confidence':confidence},indent=2),encoding='utf-8')
    return views,xyz,rgb,confidence,images,masks,depth_maps
