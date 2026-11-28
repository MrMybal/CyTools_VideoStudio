"""C4G/T4GS inference, isolated in a cancellable ProcessWorker."""
import contextlib,json,sys,time,traceback
from pathlib import Path

def viewer_quaternions(xyzw):
    """Upstream covariance uses XYZW; gsplat and our binary scene use WXYZ."""
    return xyzw[..., [3,0,1,2]]

def generate(workspace,p):
    import cv2,numpy as np,torch
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'runtime/sources/c4g'))
    from src.model.encoder.encoder_vggt import EncoderVGGT,EncoderVGGTCfg,OpacityMappingCfg
    from src.model.encoder.backbone.backbone_croco import BackboneCrocoCfg
    from src.model.encoder.common.gaussian_adapter import GaussianAdapterCfg
    out=Path(workspace)/'outputs';out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    def progress(percent,step):
        temp=Path(workspace)/'progress.tmp'
        try:
            temp.write_text(json.dumps(dict(percent=percent,step=step)),encoding='utf-8')
            temp.replace(Path(workspace)/'progress.json')
        except PermissionError:
            pass  # A Windows reader can briefly hold progress.json; never abort for telemetry.
        print(step,file=sys.stderr,flush=True)
    torch.set_num_threads(p['cpu_threads']);cv2.setNumThreads(p['cpu_threads'])
    device=torch.device('cuda',p['gpu_index']);torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    cap=cv2.VideoCapture(p['video_file'])
    try:
        fps=cap.get(cv2.CAP_PROP_FPS);total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or not np.isfinite(fps) or fps<=0 or total<2:raise ValueError('Invalid or unreadable video.')
        first=int(p['start_seconds']*fps)
        end=min(total,int(np.ceil((p['start_seconds']+p['duration_seconds'])*fps))) if p['duration_seconds']>0 else total
        if end-first<2:raise ValueError('Select at least two source frames.')
        duration=(end-first)/fps
        count=int(np.ceil(duration*p['output_fps']))
        if count>p['max_frames']:raise ValueError('Maximum frames would truncate the clip. Use Entire video - autofill or increase Maximum frames.')
        indices=np.unique(np.linspace(first,end-1,min(p['context_frames'],end-first)).round().astype(int))
        images=[]
        progress(2,f'Decoding {len(indices)} context frames; center crop {w}x{h} -> 224x224')
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx));ok,bgr=cap.read()
            if not ok:raise ValueError(f'Unable to decode frame {idx}')
            side=min(w,h);crop=bgr[(h-side)//2:(h+side)//2,(w-side)//2:(w+side)//2]
            rgb=cv2.cvtColor(cv2.resize(crop,(224,224),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            if not images:cv2.imwrite(str(out/'source-first.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            images.append(torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255)
    finally:cap.release()
    progress(8,'Loading verified C4G/T4GS checkpoint')
    checkpoint=torch.load(p['checkpoint_path'],map_location='cpu',weights_only=True)
    state={k[len('encoder.'):]:v for k,v in checkpoint['state_dict'].items() if k.startswith('encoder.')}
    cfg=EncoderVGGTCfg(name='vggt',d_feature=64,num_monocular_samples=32,
        backbone=BackboneCrocoCfg(name='vggt_multi',model='ViTLarge_BaseDecoder'),
        gaussian_adapter=GaussianAdapterCfg(gaussian_scale_min=.5,gaussian_scale_max=15.,sh_degree=0,clamping=-1),
        opacity_mapping=OpacityMappingCfg(0.,0.,1),num_gaussians=2048,
        gradient_checkpoint=False,sinusoidal_period=100)
    encoder=EncoderVGGT(cfg);encoder.load_state_dict(state,strict=True)
    del checkpoint,state
    encoder.eval().to(device)
    context={'image':((torch.stack(images).unsqueeze(0)-.5)/.5).to(device),
             'index':torch.tensor(indices-first,device=device).unsqueeze(0)}
    records=[];decode_times=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        progress(15,'Encoding temporal context once')
        # Same backbone and timestamp decoder as upstream forward. Cache features
        # once and omit the unused visualization-only DPT depth head.
        dec,_,patch_start=encoder.backbone(context,return_views=False)
        feat=dec[-1][:,:,patch_start:];b,v,n,d=feat.shape
        tokens=torch.cat((feat.reshape(b,v*n,d),encoder.gaussian_tokens.unsqueeze(0).expand(b,-1,-1)),dim=1)
        del dec,feat
        for i in range(count):
            tick=time.perf_counter();seconds=i/p['output_fps']
            timestamp=torch.tensor(min(seconds*fps,end-first-1),device=device)
            means,cov,sh,opacity,scales,rot=encoder._decode_one_timestamp(tokens,context['index'],timestamp,b,n,0,device)
            colors=(sh[0,:,:,0]*0.28209479177387814+.5).clamp(0,1)
            data=torch.cat((means[0],scales[0],viewer_quaternions(rot[0]),colors,opacity[0,:,None]),dim=-1).float().cpu().numpy().astype('<f4')
            if not np.isfinite(data).all():raise ValueError('C4G produced non-finite Gaussians.')
            name=f'frame_{i:05}.bin';data.tofile(out/name)
            records.append(dict(data=name,count=len(data),time_seconds=seconds,source_frame=first+seconds*fps))
            if i==0:
                base=np.zeros((len(data),22),dtype='<f4');base[:,:14]=data;base.tofile(out/'scene.bin')
                scene_scale=max(.01,float(np.median(np.abs(data[:,2]))))
            decode_times.append(time.perf_counter()-tick)
            progress(20+79*(i+1)/count,f'C4G timestamp {i+1}/{count}; {time.perf_counter()-started:.1f} s')
    limitations=['224x224 center crop; source edges excluded.','Sparse temporal context; reconstruction may miss fast motion.','No generative completion of unseen regions.','Camera poses and physical scale are not calibrated.','Non-commercial model weights.']
    meta=dict(format_version=1,data='scene.bin',count=2048,mode='c4g_sequence',renderer='cuda_gsplat',
        duration_seconds=duration,scene_scale=scene_scale,cameras=[dict(world_to_camera=np.eye(4).tolist())],
        sequence=dict(stride_float32=14,background_offset=2048,frames=records),source_fps=fps,playback_fps=p['output_fps'],
        source_pixels=[w,h],processed_pixels=[224,224],intrinsics=dict(focal_px=.8767*224,width=224,height=224),
        gpu_index=p['gpu_index'],limitations=limitations)
    (out/'scene.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    report=dict(frames=count,context_frames=len(indices),duration_seconds=duration,playback_fps=p['output_fps'],
        processed_pixels=[224,224],total_seconds=time.perf_counter()-started,peak_vram_gib=torch.cuda.max_memory_allocated(device)/2**30,
        checkpoint_sha256=p['checkpoint_sha256'],source_revision=p['source_revision'],decode_seconds=decode_times,limitations=limitations)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    progress(100,'C4G navigable sequence completed')
    return dict(scene_file=str(out/'scene.json'),report_file=str(out/'report.json'),bundle_directory=str(out),
        output_kind='gaussian_sequence',summary={k:report[k] for k in ('frames','playback_fps','duration_seconds','total_seconds','processed_pixels')})

if __name__=='__main__':
    request=json.load(sys.stdin)
    try:
        with contextlib.redirect_stdout(sys.stderr):result=generate(request['workspace'],request['parameters'])
        print(json.dumps(dict(ok=True,outputs=result)),flush=True)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps(dict(ok=False,code='C4GFailed',message=str(exc))),flush=True)
