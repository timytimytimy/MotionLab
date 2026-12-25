import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,readdirSync} from 'node:fs'
import {Group,Vector3} from 'three'
import {mountAnatomy} from '../src/presentation/layers.js'
import {compareValues} from '../src/presentation/difference.js'
import {createLever,createPaths} from '../src/render/guides.js'
import {forceTint,deltaTint,relativeTint,heatTint,neutral,paletteCSS} from '../src/render/palette.js'
import {difference,differenceColors} from '../src/motions/bench/comparison.js'

test('动作包和下肢适配器使用公共色板、材质和相机',()=>{
  for(const root of ['src/motions','src/families/lower-body']){
    for(const file of readdirSync(root,{recursive:true}).filter(f=>/\.(js|css|html)$/.test(f))){
      const source=readFileSync(root+'/'+file,'utf8')
      assert.doesNotMatch(source,/0x[\da-f]{6}\b|#[\da-f]{6}(?:[\da-f]{2})?\b|\brgba?\(|\bhsla?\(|new (?:T\.)?(?:Color|GridHelper|\w+Material|OrthographicCamera)\(|\bcreateStage\(/i,file)
    }
  }
})
test('图例与渲染使用同一固定标尺，差值接近零和缺失时不误报',()=>{
  assert.equal(forceTint(.25),heatTint(.5))
  assert.equal(forceTint(4),heatTint(1))
  assert.equal(forceTint(NaN),neutral)
  for(const x of [null,NaN,0])assert.equal(deltaTint(x),neutral)
  assert.equal(deltaTint(-.12),0x278dff)
  assert.equal(deltaTint(.12),0xff313f)
  for(const value of [0,.25,1])assert.ok(paletteCSS().includes(forceTint(value).toString(16)))
  for(const [a,b] of [[5,0],[null,100],[100.02,100],[112,100],[88,100]]){
    const comparison=compareValues(a,b,'N')
    assert.deepEqual(difference(a,b,'2'),comparison)
    const result=x=>({heat:{sums:[0,0,x],extensionNm:0}})
    assert.equal(differenceColors(result(a),result(b)).pectoralis_minor,relativeTint(b,a))
  }
})
function controls(tension=true){
  // The fake host limits this test to controller behavior and renderer inputs.
  const nodes=new Map()
  const host={querySelector(id){
    if(!nodes.has(id))nodes.set(id,{style:{setProperty(){}},setAttribute(){},querySelector:host.querySelector})
    return nodes.get(id)
  }}
  const api=mountAnatomy(host,()=>{},{tension})
  const apply=(mode,available=true)=>{
    let args
    api.apply({layers(...a){args=a;return {available,only:available&&a[5].bridges==='only'}}},{mode})
    return args
  }
  return {api,apply,get:host.querySelector}
}
test('图层跨动作保留，解剖原色与差异互斥，单看连接不会带到下个动作',()=>{
  const a=controls()
  a.api.reset()
  const initial=a.apply('muscles')
  assert.equal(initial[3].opacity,.5)
  assert.equal(a.api.colorMode(false),'heat')
  for(const name of ['#headCover','#atlasColor','#connective']){
    const el=a.get(name)
    el.checked=!el.checked
    el.onchange()
  }
  const link=a.get('#bridges')
  link.value='only';link.onchange()
  assert.equal(a.apply('muscles')[5].bridges,'only')
  const b=controls()
  assert.deepEqual(b.apply('focus')[5],{head:false,tendons:true,connective:false,bridges:'on'})
  assert.equal(b.api.colorMode(false),'atlas')
  b.api.clearAtlas()
  assert.equal(b.api.colorMode(true),'difference')
  assert.equal(b.apply('bones')[0],'bones')
  assert.equal(b.get('#atlasOptions').hidden,true)
  b.api.reset()
  const demo=controls(false)
  assert.equal(demo.apply('focus')[0],'focus')
  assert.equal(demo.get('#atlasOptions').hidden,true)
})
test('通用力臂使用三维力线，轨迹不依赖卧推固定帧数',()=>{
  const scene=new Group(),lever=createLever(scene)
  lever(new Vector3(3,4,0),new Vector3(),[0,-10,0],'red',true)
  const group=scene.children[0]
  assert.equal(group.children[1].scale.y,3)
  lever(null)
  assert.equal(group.visible,false)
  const paths=createPaths(scene,'joint')
  for(const n of [3,20,2]){
    paths(true,n,count=>[Array.from({length:count},()=>new Vector3())])
    assert.equal(scene.children[1].children[0].geometry.attributes.position.count,n)
  }
})
