import assert from 'node:assert/strict'
import {test} from 'node:test'
import {readFileSync} from 'node:fs'
import {Mesh} from 'three'
import {createCheers,cues,mouthAt,readVolume} from '../src/presentation/cheers.js'
import {readPortrait} from '../src/render/portrait.js'
import {speechRig} from '../src/render/speech.js'

const clips=['yeah-buddy','light-weight-baby'].map(n=>readFileSync(new URL('../assets/cheers/'+n+'.mp3',import.meta.url)))

function fixture(preferences){
  const nodes=[],frames=new Map(),poses=[]
  let initialized=0,count=0
  const output={gain:{value:1,setTargetAtTime(value){this.value=value}},connect(){}}
  const ctx={currentTime:0,state:'running',resume(){},createGain:()=>output,decodeAudioData:async buffer=>buffer.byteLength,
    createBufferSource(){
      const node={connect(target){this.target=target},disconnect(){this.disconnected=true},stop(){this.stopped=true},
        start(){nodes.push(this)}}
      return node
    }}
  const audio=createCheers(clips,{preferences,context:()=>{initialized++;return ctx},
    random:()=>(count++%2) ? .9 : .1,request:f=>{frames.set(f,f);return f},cancel:id=>frames.delete(id)})
  const complete=()=>audio.complete((a,s)=>poses.push([a,s]))
  const advance=t=>{ctx.currentTime=t;for(const f of [...frames.values()]){frames.delete(f);f()}}
  return {audio,nodes,poses,frames,advance,complete,output,initialized:()=>initialized}
}

test('默认开启但等待播放手势，两个随机区间各播一句，按音频时钟而非帧数对嘴',async()=>{
  const {audio,nodes,advance,complete,poses,initialized,frames}=fixture()
  assert.equal(audio.enabled,true)
  assert.equal(audio.volume,70)
  await complete()
  assert.equal(initialized(),0)
  await audio.enable(true)
  await complete()
  assert.deepEqual(nodes.map(n=>n.buffer),[clips[0].length])
  advance(.31)
  assert.ok(poses.at(-1)[0]>.9)
  advance(.51)
  assert.deepEqual(poses.at(-1),[0,0])
  nodes[0].onended()
  assert.equal(frames.size,0)
  await complete()
  assert.equal(nodes[1].buffer,clips[1].length)
  advance(1.51)
  assert.deepEqual(poses.at(-1),mouthAt(cues[1],1))
  await audio.enable(false)
  assert.ok(nodes[1].stopped&&nodes[1].disconnected)
  assert.equal(frames.size,0)
  assert.deepEqual(poses.at(-1),[0,0])
  await complete()
  assert.equal(nodes.length,2)
  assert.equal(initialized(),1)
})

test('循环不叠音，切换或中止时不会补播排队的音频',async()=>{
  const {audio,nodes,complete,frames}=fixture()
  await audio.enable(true)
  const pending=complete()
  audio.stop()
  await pending
  assert.equal(nodes.length,0)
  await complete()
  const late=nodes[0].onended
  await complete()
  assert.equal(nodes.length,2)
  assert.ok(nodes[0].stopped)
  late()
  assert.equal(frames.size,1)
  audio.stop()
  assert.equal(frames.size,0)
  assert.ok(nodes[1].stopped)
})

test('音频不可用时恢复静音，动作可继续播放',async()=>{
  const sound=createCheers(clips,{context(){throw Error('unavailable')}})
  await assert.rejects(sound.enable(true))
  assert.equal(sound.enabled,false)
  await sound.complete(()=>assert.fail())
})

test('喊声只驱动面部，闭嘴后网格逐点复原，头骨坐标不变',()=>{
  const bytes=readFileSync(new URL('../assets/MotionLab-Portrait-V2.glb',import.meta.url))
  const {geometry}=readPortrait(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length))
  const head=new Mesh(geometry)
  const rest=geometry.attributes.position.array.slice(),pose=head.matrix.clone()
  const set=speechRig(head)
  for(const track of cues){
    for(const [t] of track)set(...mouthAt(track,t))
    set(1,.6)
    assert.equal(head.getObjectByName('portrait-mouth').visible,true)
    const current=geometry.attributes.position.array
    let moved=0
    for(let i=0;i<rest.length;i+=3){
      assert.ok(Number.isFinite(current[i+1]))
      if(rest[i+1]!==current[i+1]){
        assert.ok(rest[i+1]<.012&&rest[i+2]>.026)
        moved++
      }
    }
    assert.ok(moved>100)
    set(0,0)
    assert.deepEqual(current,rest)
    assert.equal(head.getObjectByName('portrait-mouth').visible,false)
    assert.deepEqual(head.matrix,pose)
  }
})

test('滑杆实时调整正在播放的喊声，音量归零停止嘴型，取消静音恢复上一次音量',async()=>{
  const {audio,complete,output,nodes,poses,advance}=fixture()
  await audio.enable(true)
  assert.equal(output.gain.value,.7)
  await complete()
  assert.equal(nodes[0].target,output)
  advance(.31)
  await audio.setVolume(35)
  assert.equal(output.gain.value,.35)
  assert.ok(!nodes[0].stopped)
  await audio.setVolume(0)
  assert.equal(audio.enabled,false)
  assert.ok(nodes[0].stopped)
  assert.deepEqual(poses.at(-1),[0,0])
  await complete()
  assert.equal(nodes.length,1)
  await audio.enable(true)
  assert.equal(audio.volume,35)
  assert.equal(output.gain.value,.35)
  await complete()
  assert.equal(nodes[1].target,output)
  await audio.setVolume(125)
  assert.equal(output.gain.value,1)
})

test('刷新恢复设置，静音时上调滑杆可恢复声音，损坏或不可用的存储安全回退',async()=>{
  const settings=readVolume({getItem:()=>JSON.stringify({volume:46,muted:true})})
  const {audio,complete,output,nodes,initialized}=fixture(settings)
  assert.equal(audio.enabled,false)
  assert.equal(audio.volume,46)
  await complete()
  assert.equal(initialized(),0)
  await audio.setVolume(20)
  assert.equal(audio.enabled,true)
  assert.equal(output.gain.value,.2)
  await complete()
  assert.equal(nodes.length,1)
  for(const storage of [undefined,{getItem:()=>null},{getItem:()=>'{broken'},
    {getItem:()=>JSON.stringify({volume:150,muted:false})},{getItem(){throw Error('blocked')}}]){
    assert.deepEqual(readVolume(storage),{volume:70,muted:false})
  }
})
