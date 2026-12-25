// npm run thumbnails (optional, requires ImageMagick). Keep generated images
// in each motion package so a normal or offline build needs no graphics tools.
import {Scene,OrthographicCamera} from 'three'
import {canvasRenderer} from '../src/render/canvas.js'
import {createAvatar} from '../src/render/avatar.js'
import {surfaceLayer} from '../src/render/surface.js'
import {createEquipment as benchGear} from '../src/motions/bench/equipment.js'
import {createEquipment as legGear} from '../src/families/lower-body/equipment.js'
import {compileHuman} from '../src/simulation/contract.js'
import {cases,parameters,loadKg} from '../src/easy/scenarios.js'
import bench from '../src/motions/bench/index.js'
import squat from '../src/motions/squat/index.js'
import deadlift from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
import arm from '../src/motions/elbow-demo/index.js'
import {execFileSync} from 'node:child_process'
function decodeJPEG(jpeg){
 const data=execFileSync('convert',['jpeg:-','-depth','8','rgba:-'],{input:jpeg,maxBuffer:20*1024*1024})
 return {data,width:2048,height:2048}
}
const width=1120,height=800
// The software renderer consumes only RGBA buffers and the plate face's
// canvasTint. Omit canvas-only grid lines, text and shadow textures.
const noop=()=>{}
const ctx={createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
 createRadialGradient:()=>({addColorStop:noop}),translate:noop,rotate:noop,fillText:noop,fillRect:noop,
 beginPath:noop,setLineDash:noop,lineTo:noop,moveTo:noop,stroke:noop}
globalThis.document={createElement:()=>({getContext:()=>ctx})}
globalThis.devicePixelRatio=1
// motion, equipment, progress, yaw, pitch, vertical span and camera target Y/Z/X.
// These are menu compositions and must never change a user's camera or pose.
const shots=[
 [bench,benchGear,.48,-151,36,1.50,.075,.136],
 [squat,legGear,.5,40,11,1.32,.52,.01],
 [deadlift,legGear,.065,45,12,1.33,.46,.05],
 [sumo,legGear,.06,18,10,1.55,.50,.05],
 [arm,null,.5,63,11,.84,1.29,.125,.1],
]
for(const [m,equip,t,yaw,pitch,span,y,z,x=0] of shots){
 const scene=new Scene(),avatar=createAvatar(scene,{},decodeJPEG),gear=equip?.(scene)
 if(!await avatar.ready)throw Error('Missing portrait')
 const p=parameters(m,cases(m.id)[0]),model=m.createModel(compileHuman({}))
 const frame=model.solve(p,t,{kg:loadKg(m.id),massKg:loadKg(m.id),motor:true,inverse:false,muscles:false,column:true})
 frame.muscleView='atlas'
 avatar.layers('tension',[],null,surfaceLayer([],.685))
 avatar.update(frame)
 gear?.update(frame.equipment,{bar:true,bench:true},frame)
 const half=span*width/height/2
 const cam=new OrthographicCamera(-half,half,span/2,-span/2,.01,20)
 const a=yaw*Math.PI/180,b=pitch*Math.PI/180
 cam.position.set(x+4*Math.sin(a)*Math.cos(b),y+4*Math.sin(b),z+4*Math.cos(a)*Math.cos(b))
 cam.lookAt(x,y,z)
 gear?.orient(cam,yaw,pitch)
 const file='src/motions/'+m.id+'/thumbnail.webp'
 ctx.putImageData=({data})=>execFileSync('convert',[
  '-size',width+'x'+height,'-depth','8','rgba:-','-resize','336x240',
  '-channel','RGB','-gamma','1.13','-unsharp','0x0.7+0.6+0.02','+channel',
  '-quality','90',file
 ],{input:data})
 const renderer=canvasRenderer({getContext:()=>ctx})
 renderer.setSize(width,height)
 renderer.render(scene,cam)
 model.local?.dispose()
}
