"""Convert a validated 4DAnyone bundle to calibrated FreeTimeGS training data.
Internal adapter; invoked only with a job-owned destination. No scene is claimed here.
"""
from pathlib import Path
import json
from fractions import Fraction
import numpy as np


def write_cameras(cameras, destination, scale):
    from scipy.spatial.transform import Rotation
    destination.mkdir(parents=True, exist_ok=False)
    intrinsics, images = [], []
    for index, camera in enumerate(cameras, 1):
        k = np.asarray(camera['K'], dtype=float).copy()
        pose = np.asarray(camera['camera_to_world'], dtype=float)
        if k.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError('Invalid camera matrix')
        if not np.allclose(pose[3], [0, 0, 0, 1]) or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-5):
            raise ValueError('Camera pose is not rigid')
        width, height = camera['image_width']//scale, camera['image_height']//scale
        k[0] *= width/camera['image_width']; k[1] *= height/camera['image_height']
        w2c = np.linalg.inv(pose)
        xyzw = Rotation.from_matrix(w2c[:3,:3]).as_quat()
        quat = xyzw[[3,0,1,2]]
        intrinsics.append(f'{index} PINHOLE {width} {height} {k[0,0]} {k[1,1]} {k[0,2]} {k[1,2]}')
        values = ' '.join(str(v) for v in [*quat, *w2c[:3,3]])
        images.append(f'{index} {values} {index} cam{index-1:02d}/000000.png\n')
    (destination/'cameras.txt').write_text('\n'.join(intrinsics)+'\n')
    (destination/'images.txt').write_text('\n'.join(images)+'\n')
    (destination/'points3D.txt').write_text('# Initialization supplied separately in init.npz\n')


def prepare(bundle, destination, scale=2, keyframe_step=12):
    import av
    from PIL import Image
    from four_d_anyone import setup, MODELS
    setup()
    from fdanyone.nerfstudio.exporter import _read_cameras, _camera_records
    from fdanyone.nerfstudio.visual_hull import build_sparse_point_cloud
    from fdanyone.foreground import predict_foreground_masks
    from fdanyone.assets import resolve_foreground_model
    if scale not in (1,2,4) or keyframe_step < 1:
        raise ValueError('Unsupported scale or keyframe spacing')
    bundle, destination = Path(bundle).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    meta = json.loads((bundle/'metadata.json').read_text())
    cameras = _camera_records(_read_cameras(bundle))
    n = meta['output']['frames_per_video']; fps = Fraction(meta['output']['fps'])
    if n != 121 or fps <= 0 or len(cameras) != meta['output']['target_views']:
        raise ValueError('Inconsistent 4DAnyone output metadata')
    destination.mkdir(parents=True)
    write_cameras(cameras, destination/'sparse/0', scale)
    keyframes = sorted(set(range(0,n,keyframe_step)) | {n-1})
    selected = {}
    for camera in cameras:
        camera_id = camera['camera_id']
        video = (bundle/camera['video']).resolve()
        if not video.is_relative_to(bundle):
            raise ValueError('Video escapes the bundle')
        folder = destination/'images'/f'cam{camera_id:02d}'
        folder.mkdir(parents=True)
        count = 0
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            if stream.average_rate != fps:
                raise ValueError('Video cadence disagrees with metadata')
            for i, frame in enumerate(container.decode(stream)):
                array = frame.to_ndarray(format='rgb24')
                if array.shape[:2] != (camera['image_height'], camera['image_width']):
                    raise ValueError('Camera raster mismatch')
                img = Image.fromarray(array)
                img.resize((camera['image_width']//scale,camera['image_height']//scale),Image.Resampling.LANCZOS).save(folder/f'{i:06d}.png')
                if i in keyframes: selected[(i,camera_id)] = array
                count += 1
        if count != n: raise ValueError(f'Expected {n} frames, got {count}')
        print(f'Extracted view {camera_id+1}/{len(cameras)}', flush=True)
    order = [(t,c['camera_id']) for t in keyframes for c in cameras]
    masks = predict_foreground_masks(tuple(selected[k] for k in order), resolve_foreground_model(MODELS), 'cuda:0')
    positions, colors, times = [], [], []
    for index, t in enumerate(keyframes):
        images = tuple(selected[(t,c['camera_id'])] for c in cameras)
        binary = masks[index*len(cameras):(index+1)*len(cameras)] >= 128
        xyz, rgb = build_sparse_point_cloud(images,binary,cameras,'cuda:0')
        # Upstream hull returns Z-up Nerfstudio world. Restore 4DAnyone Y-up
        # while preserving the original OpenCV camera frames written to COLMAP.
        xyz = np.stack([xyz[:,0],xyz[:,2],-xyz[:,1]],axis=1)
        positions.append(xyz); colors.append(rgb.astype(np.float32)/255)
        times.append(np.full(len(xyz), t/(n-1),dtype=np.float32))
        print(f'Visual hull {index+1}/{len(keyframes)}: {len(xyz)} points', flush=True)
    xyz = np.concatenate(positions)
    np.savez_compressed(destination/'init.npz',positions=xyz,colors=np.concatenate(colors),
        velocities=np.zeros_like(xyz),times=np.concatenate(times),
        durations=np.full(len(xyz),2*keyframe_step/n,dtype=np.float32),
        has_velocity=np.zeros(len(xyz),dtype=bool),frame_start=0,frame_end=n,
        n_keyframes=len(keyframes),keyframe_step=keyframe_step,mode='visual_hull_zero_velocity_initialization')
    report = {'source':str(bundle),'frames':n,'fps':str(fps),'views':len(cameras),
        'scale':scale,'keyframes':keyframes,'points':len(xyz),'world_frame':'Y-up',
        'initialization':'visual hull; zero initial velocity; requires temporal optimization',
        'navigable_scene':False}
    (destination/'dataset.json').write_text(json.dumps(report,indent=2))
    return report

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('bundle');parser.add_argument('destination')
    parser.add_argument('--scale',type=int,default=2)
    parser.add_argument('--keyframe-step',type=int,default=12)
    args=parser.parse_args()
    print(json.dumps(prepare(args.bundle,args.destination,args.scale,args.keyframe_step)))
