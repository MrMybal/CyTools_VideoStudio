"""One-shot process boundary: only one JSON response goes to stdout."""
import contextlib,json,sys,traceback
from pathlib import Path
from compute_env import configure
from video_analysis import PipelineError,analyze,progress

def main():
    request=json.load(sys.stdin);p=request['parameters'];root=Path(request['workspace']);root.mkdir(exist_ok=True)
    try:
        # Native libraries may write diagnostics; process fd 1 is redirected as well.
        import os
        protocol=os.dup(1);os.dup2(2,1)
        with contextlib.redirect_stdout(sys.stderr):
            configure()
            operation=p.pop('_operation')
            if operation=='reconstruct_scene':
                from presets import resolve
                p=resolve(p)
            sequence_requested=operation=='reconstruct_scene' and p.get('temporal_representation')=='sequence' and p.get('scene_mode')!='static'
            decode_p=dict(p)
            if sequence_requested:decode_p.update(sampling='rate',sampling_fps=p['sequence_fps'],max_frames=p['sequence_max_frames'])
            report=analyze(p['video_file'],root,decode_p)
            if operation=='analyze_video':
                result={'report_file':str(root/'analysis.json'),'analysis':report}
            else:
                if report['shot_cuts_seconds']: raise PipelineError('MultipleShots','Select a continuous shot without cuts. Automatic merging of unrelated scenes is unsafe.')
                if len(report['selected_frames'])<3:raise PipelineError('InsufficientFrames','At least three usable frames are required. Lower blur filtering or increase frame count.')
                from reconstruction import train
                from scene_export import export_scene
                use_sequence=sequence_requested and (p['scene_mode']=='dynamic' or report['recommended_mode']=='dynamic')
                if use_sequence:
                    from temporal_sequence import train_sequence
                    arrays,views,metadata=train_sequence(root,report,p)
                else:arrays,views,metadata=train(root,report,p)
                progress(root,95,'Export spatial scene and viewers')
                result=export_scene(root,arrays,views,metadata,p)
            progress(root,100,'Completed')
        os.dup2(protocol,1);os.close(protocol)
        print(json.dumps({'ok':True,'outputs':result}),flush=True)
    except Exception as exc:
        if 'protocol' in locals():os.dup2(protocol,1);os.close(protocol)
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({'ok':False,'code':getattr(exc,'code','PipelineFailed'),'message':str(exc)}),flush=True)
if __name__=='__main__':main()
