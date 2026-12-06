const $ = id => document.getElementById(id);
const NX=48, NY=40, NZ=32, N=NX*NY*NZ, DX=250, DT=.5, F=9, BYTES=N*F*4;
let device, pipes, params, src, dst, pA, pB, readback, groups, running=false, busy=false, simTime=0, latest=null, glState=null, angle=.4;
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const index=(x,y,z)=>x+NX*(y+NY*z);
function status(s,c="var(--cyan)"){$("status").textContent="● "+s;$("status").style.color=c}
function config(){return {thermal:+$("thermal").value,moisture:+$("moisture").value,shear:+$("shear").value,bubble:+$("bubble").value}}
function labels(){const c=config();$("thermalOut").textContent=c.thermal.toFixed(2)+" K";$("moistureOut").textContent=c.moisture.toFixed(1)+" g/kg";$("shearOut").textContent=c.shear.toFixed(4)+" s⁻¹";$("bubbleOut").textContent=c.bubble.toFixed(1)+" km"}
["thermal","moisture","shear","bubble"].forEach(id=>$(id).addEventListener("input",labels));labels();

const shader = `
struct Cell { u:f32, v:f32, w:f32, b:f32, qv:f32, qc:f32, qr:f32, p:f32, div:f32 };
struct Params { nx:u32, ny:u32, nz:u32, count:u32, dx:f32, dt:f32, nu:f32, n2:f32 };
@group(0) @binding(0) var<storage,read_write> src:array<Cell>;
@group(0) @binding(1) var<storage,read_write> dst:array<Cell>;
@group(0) @binding(2) var<uniform> prm:Params;
@group(0) @binding(3) var<storage,read_write> pin:array<f32>;
@group(0) @binding(4) var<storage,read_write> pout:array<f32>;
fn at(x:i32,y:i32,z:i32)->u32 {
 let xx=u32(clamp(x,0,i32(prm.nx)-1));let yy=u32(clamp(y,0,i32(prm.ny)-1));let zz=u32(clamp(z,0,i32(prm.nz)-1));
 return xx+prm.nx*(yy+prm.ny*zz);
}
fn blend(a:Cell,b:Cell,t:f32)->Cell {
 var c:Cell;c.u=mix(a.u,b.u,t);c.v=mix(a.v,b.v,t);c.w=mix(a.w,b.w,t);c.b=mix(a.b,b.b,t);
 c.qv=mix(a.qv,b.qv,t);c.qc=mix(a.qc,b.qc,t);c.qr=mix(a.qr,b.qr,t);c.p=0.;c.div=0.;return c;
}
fn sample(p0:vec3<f32>)->Cell {
 let p=clamp(p0,vec3<f32>(0.),vec3<f32>(f32(prm.nx-1u),f32(prm.ny-1u),f32(prm.nz-1u)));
 let lo=vec3<i32>(floor(p));let hi=min(lo+vec3<i32>(1),vec3<i32>(i32(prm.nx)-1,i32(prm.ny)-1,i32(prm.nz)-1));let f=fract(p);
 let c000=src[at(lo.x,lo.y,lo.z)];let c100=src[at(hi.x,lo.y,lo.z)];
 let c010=src[at(lo.x,hi.y,lo.z)];let c110=src[at(hi.x,hi.y,lo.z)];
 let c001=src[at(lo.x,lo.y,hi.z)];let c101=src[at(hi.x,lo.y,hi.z)];
 let c011=src[at(lo.x,hi.y,hi.z)];let c111=src[at(hi.x,hi.y,hi.z)];
 let a=blend(blend(c000,c100,f.x),blend(c010,c110,f.x),f.y);
 let b=blend(blend(c001,c101,f.x),blend(c011,c111,f.x),f.y);return blend(a,b,f.z);
}
fn lap(field:u32,x:i32,y:i32,z:i32)->f32 {
 let c=src[at(x,y,z)];let xp=src[at(x+1,y,z)];let xm=src[at(x-1,y,z)];
 let yp=src[at(x,y+1,z)];let ym=src[at(x,y-1,z)];let zp=src[at(x,y,z+1)];let zm=src[at(x,y,z-1)];
 var s:f32=0.;
 if(field==0u){s=xp.u+xm.u+yp.u+ym.u+zp.u+zm.u-6.*c.u;}
 if(field==1u){s=xp.v+xm.v+yp.v+ym.v+zp.v+zm.v-6.*c.v;}
 if(field==2u){s=xp.w+xm.w+yp.w+ym.w+zp.w+zm.w-6.*c.w;}
 if(field==3u){s=xp.b+xm.b+yp.b+ym.b+zp.b+zm.b-6.*c.b;}
 if(field==4u){s=xp.qv+xm.qv+yp.qv+ym.qv+zp.qv+zm.qv-6.*c.qv;}
 return s/(prm.dx*prm.dx);
}
@compute @workgroup_size(4,4,4)
fn advect(@builtin(global_invocation_id) g:vec3<u32>){
 if(g.x>=prm.nx||g.y>=prm.ny||g.z>=prm.nz){return;}
 let i=g.x+prm.nx*(g.y+prm.ny*g.z);let c=src[i];
 let back=vec3<f32>(f32(g.x),f32(g.y),f32(g.z))-vec3<f32>(c.u,c.v,c.w)*prm.dt/prm.dx;
 var a=sample(back);let zkm=f32(g.z)*prm.dx/1000.;let qsat=15.5*exp(-zkm/2.35);
 let cond=max(a.qv-qsat,0.)*min(.35*prm.dt,1.);a.qv-=cond;a.qc+=cond;a.b+=cond*.0032;
 let auto=max(a.qc-.65,0.)*.018*prm.dt;a.qc-=auto;a.qr+=auto;
 let evap=min(a.qr,max(qsat-a.qv,0.)*.025*prm.dt);a.qr-=evap;a.qv+=evap;a.b-=evap*.0018;
 let fall=6.*a.qr/(a.qr+.5)*prm.dt/prm.dx;let rain=sample(back+vec3<f32>(0.,0.,fall));a.qr=rain.qr;
 let visc=prm.nu*prm.dt;
 a.u+=visc*lap(0u,i32(g.x),i32(g.y),i32(g.z));a.v+=visc*lap(1u,i32(g.x),i32(g.y),i32(g.z));
 a.w+=visc*lap(2u,i32(g.x),i32(g.y),i32(g.z))+a.b*prm.dt;
 a.b+=-prm.n2*a.w*prm.dt+visc*lap(3u,i32(g.x),i32(g.y),i32(g.z));
 a.qv=max(0.,a.qv+visc*lap(4u,i32(g.x),i32(g.y),i32(g.z)));
 a.qc=max(0.,a.qc);a.qr=max(0.,a.qr);
 if(g.z==0u||g.z==prm.nz-1u){a.w=0.;}
 if(g.x==0u||g.x==prm.nx-1u||g.y==0u||g.y==prm.ny-1u){a.u=0.;a.v=0.;}
 a.p=0.;a.div=0.;dst[i]=a;
}
@compute @workgroup_size(4,4,4)
fn divergence(@builtin(global_invocation_id) g:vec3<u32>){
 if(g.x>=prm.nx||g.y>=prm.ny||g.z>=prm.nz){return;}
 let i=g.x+prm.nx*(g.y+prm.ny*g.z);
 let du=(dst[at(i32(g.x)+1,i32(g.y),i32(g.z))].u-dst[at(i32(g.x)-1,i32(g.y),i32(g.z))].u)/(2.*prm.dx);
 let dv=(dst[at(i32(g.x),i32(g.y)+1,i32(g.z))].v-dst[at(i32(g.x),i32(g.y)-1,i32(g.z))].v)/(2.*prm.dx);
 let dw=(dst[at(i32(g.x),i32(g.y),i32(g.z)+1)].w-dst[at(i32(g.x),i32(g.y),i32(g.z)-1)].w)/(2.*prm.dx);
 dst[i].div=du+dv+dw;
}
@compute @workgroup_size(4,4,4)
fn clearPressure(@builtin(global_invocation_id) g:vec3<u32>){
 if(g.x>=prm.nx||g.y>=prm.ny||g.z>=prm.nz){return;}pout[g.x+prm.nx*(g.y+prm.ny*g.z)]=0.;
}
@compute @workgroup_size(4,4,4)
fn pressureSolve(@builtin(global_invocation_id) g:vec3<u32>){
 if(g.x>=prm.nx||g.y>=prm.ny||g.z>=prm.nz){return;}
 let i=g.x+prm.nx*(g.y+prm.ny*g.z);
 let s=pin[at(i32(g.x)+1,i32(g.y),i32(g.z))]+pin[at(i32(g.x)-1,i32(g.y),i32(g.z))]
 +pin[at(i32(g.x),i32(g.y)+1,i32(g.z))]+pin[at(i32(g.x),i32(g.y)-1,i32(g.z))]
 +pin[at(i32(g.x),i32(g.y),i32(g.z)+1)]+pin[at(i32(g.x),i32(g.y),i32(g.z)-1)];
 pout[i]=(s-dst[i].div*prm.dx*prm.dx/prm.dt)/6.;
}
@compute @workgroup_size(4,4,4)
fn project(@builtin(global_invocation_id) g:vec3<u32>){
 if(g.x>=prm.nx||g.y>=prm.ny||g.z>=prm.nz){return;}
 let i=g.x+prm.nx*(g.y+prm.ny*g.z);var c=dst[i];
 let gx=(pin[at(i32(g.x)+1,i32(g.y),i32(g.z))]-pin[at(i32(g.x)-1,i32(g.y),i32(g.z))])/(2.*prm.dx);
 let gy=(pin[at(i32(g.x),i32(g.y)+1,i32(g.z))]-pin[at(i32(g.x),i32(g.y)-1,i32(g.z))])/(2.*prm.dx);
 let gz=(pin[at(i32(g.x),i32(g.y),i32(g.z)+1)]-pin[at(i32(g.x),i32(g.y),i32(g.z)-1)])/(2.*prm.dx);
 c.u-=prm.dt*gx;c.v-=prm.dt*gy;c.w-=prm.dt*gz;if(g.z==0u||g.z==prm.nz-1u){c.w=0.;}src[i]=c;
}`;

function makeInitial(){
 const a=new Float32Array(N*F),c=config();
 for(let z=0;z<NZ;z++)for(let y=0;y<NY;y++)for(let x=0;x<NX;x++){
  const i=index(x,y,z)*F,zM=z*DX,xM=(x-NX*.5)*DX,yM=(y-NY*.5)*DX;
  const r=Math.sqrt(xM*xM+yM*yM+(zM-850)**2),radius=c.bubble*1000;
  a[i]=2+c.shear*zM;a[i+1]=-.7+.18*c.shear*zM;a[i+2]=0;
  a[i+3]=c.thermal*9.81/300*Math.exp(-((r/radius)**2));
  a[i+4]=c.moisture*Math.exp(-zM/2350);a[i+5]=0;a[i+6]=0;a[i+7]=0;a[i+8]=0;
 }return a;
}
function makeBuffer(size,usage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC){return device.createBuffer({size,usage})}
function group(pipe,entries){return device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:entries.map(([binding,buffer])=>({binding,resource:{buffer}}))})}
async function initialize(){
 if(!navigator.gpu){$("unsupported").classList.add("show");$("gpuHint").textContent="WebGPU is not available in this browser.";status("WEBGPU UNAVAILABLE","#e77f82");return}
 const adapter=await navigator.gpu.requestAdapter({powerPreference:"high-performance"});if(!adapter)throw Error("No compatible GPU adapter");
 if(BYTES>adapter.limits.maxStorageBufferBindingSize)throw Error("Device storage-buffer limit is too small for this grid");
 device=await adapter.requestDevice();
 const module=device.createShaderModule({code:shader});
 const names=["advect","divergence","clearPressure","pressureSolve","project"];
 pipes={};for(const name of names)pipes[name]=device.createComputePipeline({layout:"auto",compute:{module,entryPoint:name}});
 params=makeBuffer(256,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
 src=makeBuffer(BYTES);dst=makeBuffer(BYTES);pA=makeBuffer(N*4);pB=makeBuffer(N*4);
 readback=makeBuffer(BYTES,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
 const bytes=new ArrayBuffer(256),dv=new DataView(bytes);
 [NX,NY,NZ,N].forEach((v,i)=>dv.setUint32(i*4,v,true));
 [DX,DT,35,.00012].forEach((v,i)=>dv.setFloat32(16+i*4,v,true));
 device.queue.writeBuffer(params,0,bytes);
 groups={
  advect:group(pipes.advect,[[0,src],[1,dst],[2,params]]),
  divergence:group(pipes.divergence,[[1,dst],[2,params]]),
  clear:group(pipes.clearPressure,[[2,params],[4,pA]]),
  ab:group(pipes.pressureSolve,[[1,dst],[2,params],[3,pA],[4,pB]]),
  ba:group(pipes.pressureSolve,[[1,dst],[2,params],[3,pB],[4,pA]]),
  projectA:group(pipes.project,[[0,dst],[1,src],[2,params],[3,pA]])
 };
 await reset();$("runBtn").disabled=false;$("resetBtn").disabled=false;
 status("GPU READY","#73d5ad");$("gpuHint").textContent="WebGPU initialized · local GPU computation";
 device.lost.then(info=>{running=false;status("GPU DEVICE LOST","#e77f82");$("gpuHint").textContent=info.message||"GPU device lost"});
}
async function reset(){
 if(!device)return;running=false;$("runBtn").textContent="▶ Start";
 const init=makeInitial();device.queue.writeBuffer(src,0,init);device.queue.writeBuffer(dst,0,init);
 device.queue.writeBuffer(pA,0,new Float32Array(N));device.queue.writeBuffer(pB,0,new Float32Array(N));
 simTime=0;latest=init;render(init);metrics(init);$("frameLabel").textContent="INITIAL CONDITIONS LOADED";
}
function step(){
 const enc=device.createCommandEncoder(),pass=enc.beginComputePass(),work=[Math.ceil(NX/4),Math.ceil(NY/4),Math.ceil(NZ/4)];
 pass.setPipeline(pipes.advect);pass.setBindGroup(0,groups.advect);pass.dispatchWorkgroups(...work);
 pass.setPipeline(pipes.divergence);pass.setBindGroup(0,groups.divergence);pass.dispatchWorkgroups(...work);
 pass.setPipeline(pipes.clearPressure);pass.setBindGroup(0,groups.clear);pass.dispatchWorkgroups(...work);
 let a=true;
 for(let k=0;k<40;k++){pass.setPipeline(pipes.pressureSolve);pass.setBindGroup(0,a?groups.ab:groups.ba);pass.dispatchWorkgroups(...work);a=!a}
 // 40 iterations end in pressureA.
 pass.setPipeline(pipes.project);pass.setBindGroup(0,groups.projectA);pass.dispatchWorkgroups(...work);
 pass.end();device.queue.submit([enc.finish()]);simTime+=DT;
}
async function readState(){
 const enc=device.createCommandEncoder();enc.copyBufferToBuffer(src,0,readback,0,BYTES);device.queue.submit([enc.finish()]);
 await readback.mapAsync(GPUMapMode.READ);const a=new Float32Array(readback.getMappedRange()).slice();readback.unmap();return a;
}
function wColor(v){const t=clamp(v/18,-1,1);return t<0?[30+40*-t,100-45*-t,180-55*-t]:[55+200*t,145+75*t,175-145*t]}
function slice(canvas,data,vertical){
 const ctx=canvas.getContext("2d"),w=Math.max(1,Math.floor(canvas.clientWidth*devicePixelRatio)),h=Math.max(1,Math.floor(canvas.clientHeight*devicePixelRatio));
 canvas.width=w;canvas.height=h;const im=ctx.createImageData(w,h);
 for(let py=0;py<h;py++)for(let px=0;px<w;px++){
  const x=Math.floor(px/w*NX),y=vertical?Math.floor(NY/2):Math.floor(py/h*NY),z=vertical?NZ-1-Math.floor(py/h*NZ):2;
  const v=data[index(x,y,z)*F+2],c=wColor(v),p=(py*w+px)*4;
  im.data[p]=c[0];im.data[p+1]=c[1];im.data[p+2]=c[2];im.data[p+3]=255;
 }ctx.putImageData(im,0,0);
}
function initVolume(){
 const canvas=$("volume"),gl=canvas.getContext("webgl2",{alpha:false,antialias:true});if(!gl)return null;
 const vs=`#version 300 es
 in vec2 p;out vec2 uv;void main(){uv=p*.5+.5;gl_Position=vec4(p,0.,1.);}`;
 const fs=`#version 300 es
 precision highp float;in vec2 uv;out vec4 outColor;uniform sampler3D vol;uniform vec2 resolution;uniform float angle;
 vec2 boxHit(vec3 ro,vec3 rd){vec3 inv=1./rd;vec3 a=(-.5-ro)*inv,b=(.5-ro)*inv;vec3 lo=min(a,b),hi=max(a,b);return vec2(max(max(lo.x,lo.y),lo.z),min(min(hi.x,hi.y),hi.z));}
 void main(){vec2 q=(uv-.5)*vec2(resolution.x/resolution.y,1.);float ca=cos(angle),sa=sin(angle);vec3 ro=vec3(1.8*ca,1.15,1.8*sa),target=vec3(0.);vec3 fw=normalize(target-ro),right=normalize(cross(fw,vec3(0.,1.,0.))),up=cross(right,fw);vec3 rd=normalize(fw+q.x*right*1.08+q.y*up*1.08);vec2 t=boxHit(ro,rd);if(t.x>t.y){outColor=vec4(.02,.05,.08,1.);return;}float alpha=0.;vec3 col=vec3(0.);for(int i=0;i<112;i++){float d=max(t.x,0.)+(t.y-max(t.x,0.))*float(i)/111.;vec3 pos=ro+rd*d+.5;float den=texture(vol,pos).r;if(den>.018){float a=den*.13;vec3 c=mix(vec3(.24,.68,.86),vec3(1.,.61,.27),clamp((den-.35)*1.6,0.,1.));col+=(1.-alpha)*a*c;alpha+=(1.-alpha)*a;if(alpha>.96)break;}}outColor=vec4(mix(vec3(.02,.05,.08),col,alpha),1.);}`;
 const compile=(type,source)=>{const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s};
 const program=gl.createProgram();gl.attachShader(program,compile(gl.VERTEX_SHADER,vs));gl.attachShader(program,compile(gl.FRAGMENT_SHADER,fs));gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 const vao=gl.createVertexArray();gl.bindVertexArray(vao);const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
 const loc=gl.getAttribLocation(program,"p");gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);
 const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_3D,tex);for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_3D,p,gl.LINEAR);
 for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R])gl.texParameteri(gl.TEXTURE_3D,p,gl.CLAMP_TO_EDGE);
 return {gl,program,vao,tex};
}
function volume(data){
 if(!glState)glState=initVolume();if(!glState)return;
 const {gl,program,vao,tex}=glState,canvas=$("volume"),w=Math.max(1,Math.floor(canvas.clientWidth*devicePixelRatio)),h=Math.max(1,Math.floor(canvas.clientHeight*devicePixelRatio));
 if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
 const vox=new Uint8Array(N);for(let i=0;i<N;i++){const j=i*F;vox[i]=Math.round(clamp(Math.max(0,data[j+5])*45+Math.max(0,data[j+6])*85,0,1)*255)}
 gl.viewport(0,0,w,h);gl.useProgram(program);gl.bindVertexArray(vao);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_3D,tex);
 gl.texImage3D(gl.TEXTURE_3D,0,gl.R8,NX,NY,NZ,0,gl.RED,gl.UNSIGNED_BYTE,vox);
 gl.uniform1i(gl.getUniformLocation(program,"vol"),0);gl.uniform2f(gl.getUniformLocation(program,"resolution"),w,h);gl.uniform1f(gl.getUniformLocation(program,"angle"),angle);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
}
function render(data){volume(data);slice($("vertical"),data,true);slice($("horizontal"),data,false)}
function metrics(data){
 let mw=0,mq=0,mb=-1e9,md=0;for(let i=0;i<N;i++){const j=i*F;mw=Math.max(mw,data[j+2]);mq=Math.max(mq,data[j+5]);mb=Math.max(mb,data[j+3]);md=Math.max(md,Math.abs(data[j+8]))}
 $("mTime").textContent=simTime.toFixed(1);$("mW").textContent=mw.toFixed(2);$("mQc").textContent=mq.toFixed(2);$("mB").textContent=mb.toFixed(3);
 $("diag").innerHTML="Peak vertical velocity: "+mw.toFixed(3)+" m/s<br>Maximum cloud liquid water: "+mq.toFixed(3)+" g/kg<br>Maximum buoyancy: "+mb.toFixed(5)+" m/s²<br>Maximum residual divergence: "+md.toExponential(2)+" s⁻¹<br>Grid cells: "+N.toLocaleString()+"<br>Δt: "+DT.toFixed(2)+" s";
}
let frames=0,lastFps=performance.now();
async function tick(){
 if(!running||busy)return;busy=true;
 try{step();step();const a=await readState();latest=a;render(a);metrics(a);frames++;const now=performance.now();if(now-lastFps>1000){$("fps").textContent="GPU update: "+(frames*1000/(now-lastFps)).toFixed(1)+" Hz";frames=0;lastFps=now}
 $("frameLabel").textContent="INTEGRATING · t = "+simTime.toFixed(1)+" s";
 }catch(e){running=false;status("COMPUTE ERROR","#e77f82");$("diag").textContent=String(e)}
 finally{busy=false;if(running)requestAnimationFrame(tick)}
}
$("runBtn").addEventListener("click",()=>{running=!running;$("runBtn").textContent=running?"Ⅱ Pause":"▶ Start";status(running?"INTEGRATING":"PAUSED",running?"#73d5ad":"#e8bd73");if(running)tick()});
$("resetBtn").addEventListener("click",()=>reset());
$("volume").addEventListener("pointerdown",e=>{if(glState){glState.dragging=true;glState.lastX=e.clientX}});
$("volume").addEventListener("pointermove",e=>{if(glState?.dragging){angle+=(e.clientX-glState.lastX)*.008;glState.lastX=e.clientX;if(latest)volume(latest)}});
window.addEventListener("pointerup",()=>{if(glState)glState.dragging=false});
window.addEventListener("resize",()=>{if(latest)render(latest)});
initialize().catch(e=>{console.error(e);status("INITIALIZATION FAILED","#e77f82");$("gpuHint").textContent="WebGPU initialization error: "+e.message;$("unsupported").classList.add("show")});