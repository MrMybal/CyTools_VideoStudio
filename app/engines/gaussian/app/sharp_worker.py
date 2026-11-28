"""One-shot SHARP video worker. Heavy imports stay in the private runtime."""
import contextlib,json,sys,time,traceback,os
from pathlib import Path

def generate(workspace,p):
    import cv2,numpy as np
    # Keep the geometry worker independent from the SDK installed in the UI runtime.
    from math import ceil,isfinite
    root=Path(workspace);out=root/'outputs';out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    def progress(percent,step):
        target=root/'progress.json';temp=root/'progress.tmp'
        try:
            temp.write_text(json.dumps(dict(percent=percent,step=step)),encoding='utf-8');temp.replace(target)
        except PermissionError:
            pass  # A Windows reader can briefly hold progress.json; never abort for telemetry.
        print(step,file=sys.stderr,flush=True)
    progress(1,'Inspecting video and selected excerpt')
    source=Path(p['video_file'])
    if source.suffix.lower() not in ('.mp4','.avi','.mov','.mkv'):raise ValueError('Supported video formats: MP4, AVI, MOV, MKV.')
    cap=cv2.VideoCapture(str(source))
    try:
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or total<1 or not isfinite(fps) or fps<=0 or width<=0 or height<=0:raise ValueError('Invalid or unreadable video.')
        # Shared planner has no heavy imports; load just its pure function via the companion module.
        from sharp_plan import frame_plan
        indices,rate=frame_plan(total,fps,p['start_seconds'],p['duration_seconds'],p['sampling_fps'],p['max_frames'])
        scale=min(1.,p['target_resolution']/max(width,height));w=max(16,round(width*scale));h=max(16,round(height*scale))
        progress(3,f'Selected {len(indices)} frames at {rate:.3f} fps; {width} x {height} -> {w} x {h}')
        import shutil
        needed=len(indices)*1179648*(112 if p['export_ply'] else 56)+1179648*88+512*1024**2
        if shutil.disk_usage(out).free<needed:raise ValueError('Insufficient disk space for the selected Gaussian sequence.')
        import torch
        from sharp.models import create_predictor,PredictorParams
        from sharp.cli.predict import predict_image
        from sharp.utils.io import convert_focallength
        from sharp.utils import color_space as cs
        from sharp.utils.gaussians import save_ply
        torch.set_num_threads(p['cpu_threads']);cv2.setNumThreads(p['cpu_threads'])
        device=torch.device('cuda',p['gpu_index'])
        if not torch.cuda.is_available() or p['gpu_index']>=torch.cuda.device_count():raise ValueError('Selected CUDA GPU is unavailable.')
        torch.cuda.set_device(device);torch.cuda.reset_peak_memory_stats(device)
        progress(6,'Loading SHARP model on the selected CUDA GPU')
        model=create_predictor(PredictorParams());model.load_state_dict(torch.load(p['checkpoint_path'],map_location='cpu',weights_only=True));model.eval().to(device)
        focal=convert_focallength(w,h,p['focal_length_mm']);records=[];timings=[];ply_files=[]
        cap.set(cv2.CAP_PROP_POS_FRAMES,indices[0]);position=indices[0]
        for n,index in enumerate(indices):
            while position<index:
                if not cap.grab():raise ValueError('Video ended while seeking the selected frame.')
                position+=1
            ok,bgr=cap.read();position+=1
            if not ok:raise ValueError(f'Unable to decode source frame {index}.')
            if (bgr.shape[1],bgr.shape[0])!=(w,h):bgr=cv2.resize(bgr,(w,h),interpolation=cv2.INTER_AREA)
            image=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            if n==0:cv2.imwrite(str(out/'source-first.png'),bgr)
            t=time.perf_counter()
            g=predict_image(model,image,focal,device);torch.cuda.synchronize(device)
            timings.append(time.perf_counter()-t)
            data=torch.cat([g.mean_vectors.flatten(0,1),g.singular_values.flatten(0,1),g.quaternions.flatten(0,1),cs.linearRGB2sRGB(g.colors.flatten(0,1)).clamp(0,1),g.opacities.flatten().unsqueeze(-1)],dim=-1).detach().cpu().numpy().astype('<f4')
            if not np.isfinite(data).all():raise ValueError('Model produced non-finite Gaussian values.')
            name=f'frame_{n:05}.bin';data.tofile(out/name)
            records.append(dict(data=name,count=len(data),time_seconds=(index-indices[0])/fps,source_frame=index))
            if n==0:
                base=np.zeros((len(data),22),dtype='<f4');base[:,:14]=data;base.tofile(out/'scene.bin');scene_scale=float(np.median(data[:,2]));del base
            if p['export_ply']:
                ply=out/f'frame_{n:05}.ply';save_ply(g,focal,(h,w),ply);ply_files.append(str(ply))
            del g,data
            progress(8+90*(n+1)/len(indices),f'SHARP frame {n+1}/{len(indices)}; source {index}; {timings[-1]:.2f} s; elapsed {time.perf_counter()-started:.1f} s')
        duration=records[-1]['time_seconds']+min(1/rate,(total-indices[-1])/fps)
        meta=dict(format_version=1,data='scene.bin',count=1179648,mode='sharp_sequence',renderer='cuda_gsplat',duration_seconds=duration,scene_scale=scene_scale,cameras=[dict(world_to_camera=np.eye(4).tolist())],sequence=dict(stride_float32=14,background_offset=1179648,frames=records),source_fps=fps,playback_fps=rate,source_pixels=[width,height],processed_pixels=[w,h],intrinsics=dict(focal_px=float(focal),width=w,height=h),gpu_index=p['gpu_index'],limitations=['Independent per-frame predictions; no temporal optimization.','Camera movement in the source is not registered into a common world.','Hidden regions are not completed.','Focal length is assumed unless supplied.'])
        (out/'scene.json').write_text(json.dumps(meta,indent=2))
        report=dict(frames=len(records),source_fps=fps,playback_fps=rate,duration_seconds=duration,start_seconds=indices[0]/fps,source_pixels=[width,height],processed_pixels=[w,h],inference_seconds=timings,total_seconds=time.perf_counter()-started,peak_vram_gib=torch.cuda.max_memory_allocated(device)/2**30,device=str(device),parameters={k:v for k,v in p.items() if k not in ('video_file','checkpoint_path')},limitations=meta['limitations'])
        (out/'report.json').write_text(json.dumps(report,indent=2));progress(100,'SHARP sequence completed')
        return dict(scene_file=str(out/'scene.json'),report_file=str(out/'report.json'),bundle_directory=str(out),ply_files=ply_files,output_kind='gaussian_sequence',summary={k:report[k] for k in ('frames','playback_fps','duration_seconds','total_seconds','processed_pixels')})
    finally:cap.release()

def main():
    request=json.load(sys.stdin)
    try:
        with contextlib.redirect_stdout(sys.stderr):result=generate(request['workspace'],request['parameters'])
        print(json.dumps(dict(ok=True,outputs=result)),flush=True)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr);print(json.dumps(dict(ok=False,code='SharpFailed',message=str(exc))),flush=True)
if __name__=='__main__':main()
