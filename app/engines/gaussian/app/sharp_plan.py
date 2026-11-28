"""Pure frame selection shared by worker, UI and tests."""
import math

def frame_plan(total,fps,start,duration,sampling,maximum):
    if total<1 or not math.isfinite(fps) or fps<=0:raise ValueError('Video has no usable frame count or frame rate.')
    first=max(0,int(math.ceil(start*fps-1e-6)))
    end=total if duration==0 else min(total,int(math.ceil((start+duration)*fps-1e-6)))
    if first>=end:raise ValueError('The selected excerpt is outside the video.')
    rate=min(fps,sampling) if sampling>0 else fps
    count=int(math.ceil((end-first)*rate/fps-1e-8))
    if count>maximum:raise ValueError(f'Excerpt requires {count} frames; the limit is {maximum}. Shorten the duration or increase Maximum frames.')
    indices=sorted(set(first+int(round(i*fps/rate)) for i in range(count)))
    return [i for i in indices if i<end],rate

