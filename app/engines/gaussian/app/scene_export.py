"""Composable Gaussian scene exports, no pickled model objects."""
from pathlib import Path
import json,shutil
import numpy as np
from plyfile import PlyData,PlyElement

def export_scene(root,arrays,views,metadata,p):
    root=Path(root);out=root/'outputs';out.mkdir(exist_ok=True)
    n=len(arrays['means']); names=['x','y','z','nx','ny','nz']+[f'f_dc_{i}' for i in range(3)]
    rest=arrays['sh'][:,1:,:].transpose(0,2,1).reshape(n,-1)
    names += [f'f_rest_{i}' for i in range(rest.shape[1])]+['opacity']+[f'scale_{i}' for i in range(3)]+[f'rot_{i}' for i in range(4)]
    values=np.concatenate([arrays['means'],np.zeros((n,3)),arrays['sh'][:,0,:],rest,arrays['opacities'][:,None],arrays['scales'],arrays['quats']],axis=1)
    records=np.empty(n,dtype=[(name,'<f4') for name in names])
    for i,name in enumerate(names):records[name]=values[:,i]
    PlyData([PlyElement.describe(records,'vertex')],text=False).write(str(out/'scene.ply'))
    rgb=np.clip(.5+.28209479177387814*arrays['sh'][:,0],0,1)
    opacity=1/(1+np.exp(-np.clip(arrays['opacities'],-30,30)))
    scale=np.exp(arrays['scales']);q=arrays['quats']
    # Common 32-byte .splat format: xyz, scale, RGBA8, wxyz8.
    dtype=np.dtype([('position','<f4',(3,)),('scale','<f4',(3,)),('rgba','u1',(4,)),('rotation','u1',(4,))])
    splats=np.empty(n,dtype=dtype);splats['position']=arrays['means'];splats['scale']=scale
    splats['rgba']=np.round(np.column_stack([rgb,opacity])*255).astype('u1')
    splats['rotation']=np.clip(q*128+128,0,255).astype('u1')
    if p['export_format'] in ('both','splat'):splats.tofile(out/'scene.splat')
    # Viewer contract: 22 float32 little-endian values per Gaussian. SH0 preview only.
    packed=np.column_stack([arrays['means'],scale,q,rgb,opacity,arrays['velocity'],arrays['acceleration'],arrays['time_center'],arrays['movable']]).astype('<f4')
    packed.tofile(out/'scene.bin')
    metadata.update({'format':'cytools-gaussian-scene','schemaVersion':1,'data':'scene.bin','stride_float32':22,'count':n,
        'fields':['xyz:3','scale_linear:3','quaternion_wxyz:4','rgba_linear:4','velocity:3','acceleration:3','time_center:1','movable:1'],
        'coordinate_system':'OpenCV world; camera +Z forward, +Y down','temporal_model':'mean(t)=mean+movable*(velocity*(t-center)+acceleration*(t-center)^2); opacity*=exp(-.5*((t-center)/window)^2*movable)',
        'time_domain':[0,1],'ply_semantics':'Canonical Gaussian centers; temporal parameters are in gaussians.npz and scene.bin, not the static PLY.',
        'viewer_sh_degree':0,'quest_status':'WebXR export implemented; headset performance and controls require device validation',
        'cameras':views,'parameters':p})
    if metadata.get('sequence'):
        metadata.update(schemaVersion=2,temporal_model='independent 3D Gaussian frames at recorded timestamps',ply_semantics='First timestamp only; temporal directory required for animation.',quest_status='Native temporal player only; WebXR sequence playback not implemented.')
    (out/'scene.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    shutil.copy2(root/'analysis.json',out/'analysis.json');shutil.copy2(root/'cameras.json',out/'cameras.json')
    result={'scene_file':str(out/'scene.json'),'gaussian_file':str(out/'scene.ply'),'native_file':str(out/'gaussians.npz'),
        'report_file':str(out/'analysis.json'),'mode':metadata['mode'],'gaussian_count':n,'warnings':metadata['warnings']}
    if (p['build_pc_viewer'] or p['build_quest_viewer']) and not metadata.get('sequence'):
        destination=out/'viewer';shutil.copytree(Path(__file__).with_name('web_viewer'),destination,dirs_exist_ok=True)
        result['viewer_file']=str(destination/'index.html')
    return result
