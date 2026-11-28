import * as THREE from 'three';
import {VRButton} from './vendor/VRButton.js';
const status=document.querySelector('#status');
try {
const metadata=await (await fetch('../scene.json')).json();
if(metadata.format!=='cytools-gaussian-scene'||metadata.schemaVersion!==1||metadata.count>2000000)throw new Error('Unsupported scene contract');
const path=new URL(metadata.data,new URL('../scene.json',location.href));
if(path.origin!==location.origin || !path.pathname.startsWith(new URL('../',location.href).pathname))throw new Error('Scene path outside bundle');
const data=new Float32Array(await(await fetch(path)).arrayBuffer());
if(data.length!==metadata.count*22)throw new Error('Invalid scene size');
const renderer=new THREE.WebGLRenderer({antialias:false});renderer.setSize(innerWidth,innerHeight);renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.xr.enabled=true;
document.body.append(renderer.domElement);document.body.append(VRButton.createButton(renderer));
const scene=new THREE.Scene();scene.background=new THREE.Color('#131922');
const camera=new THREE.PerspectiveCamera(50,innerWidth/innerHeight,.01,1000);const rig=new THREE.Group();rig.add(camera);scene.add(rig);
let mesh,geometry,buffer,sourceIndices,playing=false,t=0;let speed=2;const keys=new Set();
function reset(){const v=new THREE.Matrix4().set(...metadata.cameras[0].world_to_camera.flat());v.invert().multiply(new THREE.Matrix4().makeScale(1,-1,-1));v.decompose(rig.position,rig.quaternion,rig.scale);camera.position.set(0,0,0);camera.quaternion.identity();}
reset();
const vertex=`precision highp float;uniform mat4 modelViewMatrix;uniform mat4 projectionMatrix;uniform vec2 viewport;attribute vec3 position;attribute vec3 mean;attribute vec3 scale;attribute vec4 quat;attribute vec4 rgba;varying vec2 uv;varying vec4 color;
mat3 tmat(mat3 m){return mat3(m[0][0],m[1][0],m[2][0],m[0][1],m[1][1],m[2][1],m[0][2],m[1][2],m[2][2]);}
void main(){vec4 cam=modelViewMatrix*vec4(mean,1.);vec4 clip=projectionMatrix*cam;uv=position.xy*3.;color=rgba;if(cam.z>=-.03 || abs(clip.x)>clip.w*1.3 || abs(clip.y)>clip.w*1.3){gl_Position=vec4(2,2,2,1);return;}
vec4 q=normalize(quat);float w=q.x,x=q.y,y=q.z,z=q.w;mat3 R=mat3(1.-2.*(y*y+z*z),2.*(x*y+z*w),2.*(x*z-y*w),2.*(x*y-z*w),1.-2.*(x*x+z*z),2.*(y*z+x*w),2.*(x*z+y*w),2.*(y*z-x*w),1.-2.*(x*x+y*y));mat3 S=mat3(scale.x*scale.x,0.,0.,0.,scale.y*scale.y,0.,0.,0.,scale.z*scale.z);mat3 C=mat3(modelViewMatrix)*R*S*tmat(R)*tmat(mat3(modelViewMatrix));float d=-cam.z;float fx=projectionMatrix[0][0]*viewport.x*.5,fy=projectionMatrix[1][1]*viewport.y*.5;vec3 jx=vec3(fx/d,0.,fx*cam.x/(d*d));vec3 jy=vec3(0.,fy/d,fy*cam.y/(d*d));float a=dot(jx,C*jx)+.3,b=dot(jx,C*jy),c=dot(jy,C*jy)+.3;float mid=.5*(a+c),delta=sqrt(max(0.,.25*(a-c)*(a-c)+b*b));float l1=max(.1,mid+delta),l2=max(.1,mid-delta);vec2 e=abs(b)>.00001?normalize(vec2(b,l1-a)):(a>=c?vec2(1.,0.):vec2(0.,1.));vec2 offset=3.*(position.x*sqrt(l1)*e+position.y*sqrt(l2)*vec2(-e.y,e.x));gl_Position=vec4(clip.xy/clip.w+2.*offset/viewport,clip.z/clip.w,1.);}`;
const fragment=`precision highp float;varying vec2 uv;varying vec4 color;void main(){float a=exp(-.5*dot(uv,uv))*color.a;if(a<.003)discard;gl_FragColor=vec4(color.rgb,min(.99,a));}`;
const material=new THREE.RawShaderMaterial({vertexShader:vertex,fragmentShader:fragment,uniforms:{viewport:{value:new THREE.Vector2(innerWidth,innerHeight)}},transparent:true,depthTest:false,depthWrite:false,side:THREE.DoubleSide});
function build(){if(mesh){scene.remove(mesh);geometry.dispose();}let count=Math.min(metadata.count,Number(document.querySelector('#quality').value));sourceIndices=Array.from({length:count},(_,i)=>Math.floor(i*metadata.count/count));buffer=new Float32Array(count*14);geometry=new THREE.InstancedBufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute([-1,-1,0,1,-1,0,-1,1,0,-1,1,0,1,-1,0,1,1,0],3));const interleaved=new THREE.InstancedInterleavedBuffer(buffer,14);for(const [name,size,offset] of [['mean',3,0],['scale',3,3],['quat',4,6],['rgba',4,10]])geometry.setAttribute(name,new THREE.InterleavedBufferAttribute(interleaved,size,offset));geometry.instanceCount=count;mesh=new THREE.Mesh(geometry,material);mesh.frustumCulled=false;mesh.onBeforeRender=(_r,_s,cam)=>{const v=cam.viewport;material.uniforms.viewport.value.set(v?v.z:renderer.domElement.width,v?v.w:renderer.domElement.height);};scene.add(mesh);}
build();document.querySelector('#quality').onchange=build;document.querySelector('#reset').onclick=reset;document.querySelector('#play').onclick=()=>playing=!playing;document.querySelector('#time').oninput=e=>t=+e.target.value;document.querySelector('#speed').onchange=e=>speed=Math.max(.01,+e.target.value||2);
const canvas=renderer.domElement;let dragging=false;canvas.onpointerdown=e=>{dragging=true;canvas.setPointerCapture(e.pointerId);};canvas.onpointerup=()=>dragging=false;canvas.onpointermove=e=>{if(dragging&&!renderer.xr.isPresenting){rig.rotateOnWorldAxis(new THREE.Vector3(0,1,0),-e.movementX*.003);rig.rotateX(-e.movementY*.003);}};
canvas.onwheel=e=>{speed*=Math.exp(-Math.sign(e.deltaY)*.1);document.querySelector('#speed').value=speed.toFixed(2);};window.onkeydown=e=>{if(!['INPUT','SELECT'].includes(e.target.tagName))keys.add(e.code);};window.onkeyup=e=>keys.delete(e.code);window.onblur=()=>keys.clear();
for(let i=0;i<2;i++){const controller=renderer.xr.getController(i);controller.addEventListener('selectstart',()=>playing=!playing);controller.addEventListener('squeezestart',reset);rig.add(controller);}
let previous=performance.now(),frame=0,lastReport=previous;const point=new THREE.Vector3(),cameraWorld=new THREE.Vector3(),forward=new THREE.Vector3();
renderer.setAnimationLoop(now=>{let dt=Math.min(.1,(now-previous)/1000);previous=now;if(playing){t=(t+dt/Math.max(1,metadata.duration_seconds))%1;document.querySelector('#time').value=t;}
let x=(keys.has('KeyD')||keys.has('ArrowRight')?1:0)-(keys.has('KeyA')||keys.has('ArrowLeft')?1:0),z=(keys.has('KeyS')||keys.has('ArrowDown')?1:0)-(keys.has('KeyW')||keys.has('ArrowUp')?1:0),y=(keys.has('KeyE')?1:0)-(keys.has('KeyQ')?1:0);
const session=renderer.xr.getSession();if(session)for(const input of session.inputSources){if(input.gamepad){x+=input.gamepad.axes[2]||0;z+=input.gamepad.axes[3]||0;}}
rig.translateX(x*speed*dt);rig.translateZ(z*speed*dt);rig.translateY(y*speed*dt);camera.getWorldPosition(cameraWorld);camera.getWorldDirection(forward);
const sorted=sourceIndices.map(i=>{let o=i*22,d=t-data[o+20],moving=data[o+21];return [i,(data[o]+moving*(data[o+14]*d+data[o+17]*d*d)-cameraWorld.x)*forward.x+(data[o+1]+moving*(data[o+15]*d+data[o+18]*d*d)-cameraWorld.y)*forward.y+(data[o+2]+moving*(data[o+16]*d+data[o+19]*d*d)-cameraWorld.z)*forward.z];}).sort((a,b)=>b[1]-a[1]);
for(let j=0;j<sorted.length;j++){let o=sorted[j][0]*22,b=j*14,d=t-data[o+20],moving=data[o+21];buffer.set(data.subarray(o,o+14),b);for(let k=0;k<3;k++)buffer[b+k]+=moving*(data[o+14+k]*d+data[o+17+k]*d*d);if(metadata.mode.startsWith('dynamic'))buffer[b+13]*=Math.exp(-.5*(d/metadata.temporal_window)**2*moving);}
geometry.getAttribute('mean').data.needsUpdate=true;renderer.render(scene,camera);frame++;if(now-lastReport>1000){status.textContent=`${metadata.mode} · ${sourceIndices.length.toLocaleString()} splats · ${frame} FPS`;frame=0;lastReport=now;}});
window.onresize=()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);};
} catch(error){status.textContent=String(error);console.error(error);}
