"""Bounded single-shot video decoding and heuristic motion diagnostics."""
from pathlib import Path
import json, math
import cv2
import numpy as np

class PipelineError(Exception):
    def __init__(self, code, message): self.code=code; super().__init__(message)

def progress(root, percent, step):
    path=Path(root)/'progress.json'; temp=path.with_suffix('.tmp')
    try:
        temp.write_text(json.dumps({'percent':percent,'step':step}),encoding='utf-8'); temp.replace(path)
    except PermissionError:
        pass  # A Windows reader can briefly hold the previous progress file; never abort training for telemetry.

def analyze(video, root, p):
    root=Path(root); frames=root/'frames'; frames.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise PipelineError('InvalidVideo','The video cannot be decoded.')
    fps=float(cap.get(cv2.CAP_PROP_FPS)); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps<=0 or total<3 or width<16 or height<16:
        cap.release(); raise PipelineError('InvalidVideo','Missing duration, frame rate or dimensions.')
    if total/fps>p['max_duration_seconds']:
        cap.release(); raise PipelineError('VideoTooLong','Split the video into one short shot before reconstruction.')
    scale=min(1.,p['target_resolution']/max(width,height)); size=(max(16,round(width*scale)),max(16,round(height*scale)))
    mode=p['sampling']; maximum=p['max_frames']
    if mode=='rate':
        rate=min(fps,p['sampling_fps'])
        indices=set(np.minimum(total-1,np.floor(np.arange(0,total/fps,1/rate)*fps+.5).astype(int)).tolist())
        if len(indices)>maximum:
            cap.release(); raise PipelineError('FrameLimit',f'Cadence requires {len(indices)} frames, above max_frames={maximum}; temporal frames will not be silently discarded.')
    elif mode=='fixed': indices=set(np.linspace(0,total-1,min(total,maximum),dtype=int).tolist())
    elif mode=='all':
        if total>maximum: cap.release(); raise PipelineError('FrameLimit','All frames exceeds max_frames. Increase it or select another sampling mode.')
        indices=set(range(total))
    else:
        step=p['frame_skip'] if mode=='skip' else max(1,round(fps/p['sampling_fps']))
        candidates=list(range(0,total,step))
        if len(candidates)>maximum: candidates=[candidates[i] for i in np.linspace(0,len(candidates)-1,maximum,dtype=int)]
        indices=set(candidates)
    chosen=[]; motion=[]; dynamic=[]; residual_masks=[]; previous=None; prev_hist=None; cuts=[]; sharpness=[]
    decoded=0; rejected_blur=0; rejected_redundancy=0
    try:
        for i in range(total):
            ok,frame=cap.read()
            if not ok: break
            decoded+=1
            if i not in indices: continue
            frame=cv2.resize(frame,size,interpolation=cv2.INTER_AREA)
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            sharp=float(cv2.Laplacian(gray,cv2.CV_64F).var()); sharpness.append(sharp)
            hist=cv2.calcHist([gray],[0],None,[32],[0,256]); cv2.normalize(hist,hist)
            cut=prev_hist is not None and cv2.compareHist(prev_hist,hist,cv2.HISTCMP_BHATTACHARYYA)>.7
            if cut: cuts.append(i/fps)
            prev_hist=hist
            score=0.; fraction=0.; mask=np.zeros_like(gray)
            if previous is not None and not cut:
                pts=cv2.goodFeaturesToTrack(previous,1000,.01,8)
                if pts is not None and len(pts)>=12:
                    nxt,status,_=cv2.calcOpticalFlowPyrLK(previous,gray,pts,None)
                    a=pts[status.ravel()==1].reshape(-1,2); b=nxt[status.ravel()==1].reshape(-1,2)
                    if len(a)>=12:
                        h,inliers=cv2.findHomography(a,b,cv2.RANSAC,3.)
                        if h is not None:
                            predicted=cv2.perspectiveTransform(a[:,None,:],h)[:,0]
                            residual=np.linalg.norm(predicted-b,axis=1)
                            score=float(np.median(np.linalg.norm(b-a,axis=1))/math.hypot(*size))
                            moving=residual>max(3.,np.median(residual)*4)
                            fraction=float(np.mean(moving))
                            for point in b[moving]: cv2.circle(mask,tuple(point.astype(int)),12,255,-1)
                            mask=cv2.dilate(mask,np.ones((7,7),np.uint8))
            motion.append(score); dynamic.append(fraction)
            previous=gray
            if mode!='rate' and sharp<p['blur_threshold']: rejected_blur+=1; continue
            if mode=='adaptive' and chosen and score<p['adaptive_min_motion'] and fraction<.05:
                rejected_redundancy+=1; continue
            name=f'{len(chosen):06d}.png'; cv2.imwrite(str(frames/name),frame)
            mask_path=frames/(name+'.mask.png'); cv2.imwrite(str(mask_path),mask)
            chosen.append({'name':name,'source_index':i,'time_seconds':i/fps,'sharpness':sharp,'motion':score,'dynamic_fraction':fraction})
            progress(root,2+13*decoded/total,'Decode and analyze video')
    finally: cap.release()
    if decoded<total*.95: raise PipelineError('TruncatedVideo','Video decoding ended before its declared duration.')
    camera=float(np.median(motion)) if motion else 0.
    dyn=float(np.quantile(dynamic,.8)) if dynamic else 0.
    warnings=[]
    if cuts: warnings.append('Shot cuts detected. Reconstruction requires a single continuous shot.')
    if camera<.001: warnings.append('Little image motion: camera may be fixed or parallax insufficient. Rotation is not triangulation.')
    if rejected_blur: warnings.append(f'{rejected_blur} blurry sampled frames rejected.')
    if dyn>.15: warnings.append('Residual motion may be moving objects, parallax, occlusion or tracking errors; classification is heuristic.')
    if len(chosen)<6: warnings.append('Fewer than six useful frames.')
    report={'schemaVersion':1,'source_pixels':[width,height],'processed_pixels':list(size),'fps':fps,'duration_seconds':total/fps,
        'sampled_fps': (len(chosen)/(total/fps)), 'cadence_preserved':mode=='rate',
        'decoded_frames':decoded,'selected_frames':chosen,'shot_cuts_seconds':cuts,'rejected_blur':rejected_blur,
        'rejected_redundancy':rejected_redundancy,'camera_motion_score':min(1.,camera*50),'dynamic_content_score':min(1.,dyn),
        'reconstruction_difficulty_score':float(np.clip(1-min(1,camera*50)+dyn,0,1)),
        'recommended_mode':'dynamic' if dyn>p['dynamic_threshold'] else 'static','warnings':warnings,
        'confidence_kind':'uncalibrated heuristic; geometric confidence is available only after SfM',
        'vr_navigation_quality_estimate':'Unknown until spatial reconstruction and headset test'}
    (root/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report
