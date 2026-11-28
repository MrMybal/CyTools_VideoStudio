"""Thread-owned OpenGL Gaussian preview. SH0 appearance; native temporal deformation."""
import threading,time,math,json
from pathlib import Path
import numpy as np
from mesh_viewer import Camera

VERTEX='''#version 330
in vec2 corner; in vec3 mean; in vec3 scale; in vec4 quat; in vec4 rgba;
uniform mat4 view; uniform mat4 projection; uniform vec2 viewport;
out vec2 uv; out vec4 color;
void main(){
 vec4 cam=view*vec4(mean,1.); vec4 clip=projection*cam; uv=corner*3.; color=rgba;
 if(cam.z>=-0.03 || abs(clip.x)>clip.w*1.3 || abs(clip.y)>clip.w*1.3){gl_Position=vec4(2,2,2,1);return;}
 vec4 q=normalize(quat);float w=q.x,x=q.y,y=q.z,z=q.w;
 mat3 R=mat3(1.-2.*(y*y+z*z),2.*(x*y+z*w),2.*(x*z-y*w),2.*(x*y-z*w),1.-2.*(x*x+z*z),2.*(y*z+x*w),2.*(x*z+y*w),2.*(y*z-x*w),1.-2.*(x*x+y*y));
 mat3 S=mat3(scale.x*scale.x,0,0,0,scale.y*scale.y,0,0,0,scale.z*scale.z);
 mat3 C=mat3(view)*R*S*transpose(R)*transpose(mat3(view));
 float d=-cam.z;float fx=projection[0][0]*viewport.x*.5,fy=projection[1][1]*viewport.y*.5;
 vec3 jx=vec3(fx/d,0,fx*cam.x/(d*d));vec3 jy=vec3(0,fy/d,fy*cam.y/(d*d));
 float a=dot(jx,C*jx)+.3,b=dot(jx,C*jy),c=dot(jy,C*jy)+.3;
 float mid=.5*(a+c),delta=sqrt(max(0.,.25*(a-c)*(a-c)+b*b));
 float l1=max(.1,mid+delta),l2=max(.1,mid-delta);
 vec2 e=abs(b)>.00001?normalize(vec2(b,l1-a)): (a>=c?vec2(1,0):vec2(0,1));
 vec2 offset=3.*(corner.x*sqrt(l1)*e+corner.y*sqrt(l2)*vec2(-e.y,e.x));
 gl_Position=vec4(clip.xy/clip.w+2.*offset/viewport,clip.z/clip.w,1.);
}
'''
FRAGMENT='''#version 330
in vec2 uv;in vec4 color;out vec4 frag;
void main(){float a=exp(-.5*dot(uv,uv))*color.a;if(a<.003)discard;frag=vec4(color.rgb,min(.99,a));}
'''

class SplatRenderer:
    def __init__(self,path):
        self.path=Path(path);self.meta=json.loads(self.path.read_text('utf-8'))
        blob=(self.path.parent/self.meta['data']).resolve()
        if not blob.is_relative_to(self.path.parent.resolve()):raise ValueError('Scene data must stay in the scene directory')
        if self.meta['count']>2000000 or blob.stat().st_size!=self.meta['count']*88:raise ValueError('Invalid scene size')
        self.data=np.memmap(blob,dtype='<f4',mode='r',shape=(self.meta['count'],22))
        self.sequence=self.meta.get('sequence')
        self.sequence_index=-1;self.sequence_data=None;self.sequence_changes=0
        if self.sequence:
            import bisect
            frames=self.sequence['frames']
            if not frames or self.sequence['stride_float32']!=14:raise ValueError('Invalid temporal sequence')
            times=[v['time_seconds'] for v in frames]
            if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('Non-monotonic temporal frames')
            self.sequence_times=times
            for record in frames:
                path=(self.path.parent/record['data']).resolve()
                if not path.is_relative_to(self.path.parent.resolve()) or record['count']>2000000 or path.stat().st_size!=record['count']*56:raise ValueError('Invalid temporal frame')
        self.camera=Camera();self.reset();self.size=(800,450);self.time=0.;self.limit=50000;self.background=(.025,.03,.04)
        self.frame=None;self.error='';self.fps=0.;self.closed=threading.Event();self.lock=threading.Lock()
        self.frames=0;self.triangles=0;self.points=len(self.data)
        self.is_temporal=bool(self.sequence) or self.meta.get('mode','').startswith('dynamic')
        self.thread=threading.Thread(target=self._loop,daemon=True);self.thread.start()
    def reset(self):
        view=np.array(self.meta['cameras'][0]['world_to_camera']);inverse=np.linalg.inv(view)
        self.camera.eye=inverse[:3,3].copy();self.camera.basis=inverse[:3,:3]@np.diag([1,-1,-1])
        self.camera.distance=max(.1,self.meta.get('scene_scale',4.));self.camera.pivot=self.camera.eye-self.camera.basis[:,2]*self.camera.distance
    @property
    def image(self):return self.frame
    def _loop(self):
        try:
            import moderngl
            ctx=moderngl.create_standalone_context();prog=ctx.program(vertex_shader=VERTEX,fragment_shader=FRAGMENT)
            quad=ctx.buffer(np.array([[-1,-1],[1,-1],[-1,1],[1,1]],'f4').tobytes());instances=ctx.buffer(reserve=self.limit*14*4)
            vao=ctx.vertex_array(prog,[(quad,'2f','corner'),(instances,'3f 3f 4f 4f /i','mean','scale','quat','rgba')]);fbo=None;last_size=None
            previous=None
            ctx.enable(moderngl.BLEND);ctx.blend_func=moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA
            while not self.closed.is_set():
                started=time.perf_counter();width,height=self.size
                if (width,height)!=last_size:
                    if fbo:fbo.release()
                    fbo=ctx.simple_framebuffer((width,height),components=3);last_size=(width,height)
                with self.lock:
                    view=np.eye(4);view[:3,:3]=self.camera.basis.T;view[:3,3]=-self.camera.basis.T@self.camera.eye
                    projection=self.camera.matrices(width/height)@np.linalg.inv(view)
                    t=self.time;limit=self.limit
                state=(width,height,view.tobytes(),projection.tobytes(),t,limit,self.background)
                if state==previous:
                    self.closed.wait(1/30)
                    continue
                previous=state
                if self.sequence:
                    import bisect
                    index=max(0,min(len(self.sequence_times)-1,bisect.bisect_right(self.sequence_times,t*self.meta['duration_seconds'])-1))
                    if index!=self.sequence_index:
                        record=self.sequence['frames'][index]
                        foreground=np.memmap(self.path.parent/record['data'],dtype='<f4',mode='r',shape=(record['count'],14))
                        background=self.data[self.sequence['background_offset']:,:14]
                        step=max(1,math.ceil((len(foreground)+len(background))/limit))
                        self.sequence_data=np.concatenate((foreground[::step],background[(-len(foreground))%step::step]))
                        self.sequence_index=index;self.sequence_changes+=1
                    current=self.sequence_data
                else:
                    step=max(1,int(math.ceil(len(self.data)/limit)));data=self.data[::step];current=data[:,:14].copy();dt=t-data[:,20]
                    current[:,:3]+=data[:,21,None]*(data[:,14:17]*dt[:,None]+data[:,17:20]*dt[:,None]**2)
                    if self.meta['mode'].startswith('dynamic'):current[:,13]*=np.exp(-.5*(dt/self.meta['temporal_window'])**2*data[:,21])
                if not np.isfinite(current).all():raise ValueError('Non-finite splats')
                depths=current[:,:3]@view[2,:3]+view[2,3];current=current[np.argsort(depths)]
                instances.write(np.ascontiguousarray(current,dtype='f4').tobytes());fbo.use();fbo.clear(*self.background)
                prog['view'].write(view.astype('f4').T.tobytes());prog['projection'].write(projection.astype('f4').T.tobytes());prog['viewport'].value=(width,height)
                vao.render(mode=moderngl.TRIANGLE_STRIP,vertices=4,instances=len(current))
                self.frame=np.frombuffer(fbo.read(components=3,alignment=1),np.uint8).reshape(height,width,3)[::-1].copy()
                self.frames+=1
                self.closed.wait(max(0.,1/60-(time.perf_counter()-started)));self.fps=1/max(.001,time.perf_counter()-started)
            vao.release();quad.release();instances.release();fbo.release();prog.release();ctx.release()
        except Exception as exc:self.error=str(exc)
    def close(self):self.closed.set();self.thread.join(timeout=10)


def create_renderer(path):
    """Select a renderer from scene metadata without loading any generation model."""
    meta=json.loads(Path(path).read_text('utf-8'))
    if meta.get('renderer')=='cuda_gsplat' or meta.get('mode')=='sharp_sequence':
        from cuda_splat_viewer import CudaSplatRenderer
        viewer=CudaSplatRenderer(path);viewer.limit=meta['count'];return viewer
    return SplatRenderer(path)
