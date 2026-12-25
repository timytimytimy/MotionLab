import {mountSurface} from './surface.js'
import {muscleView} from '../render/palette.js'

// Display preferences survive a package switch. Isolation and comparison
// depend on the selected motion and are deliberately local to its editor.
const defaults={head:true,connective:true,tendons:true,bridges:'on',atlas:false}
const prefs={...defaults}
export function mountLayers({$,signal},button,box,refresh){
  const layers=mountAnatomy($('[data-anatomy-layers]'),refresh)
  function toggle(open){
    box.hidden=!open
    button.setAttribute('aria-expanded',String(open))
  }
  toggle(false)
  button.onclick=()=>toggle(box.hidden)
  document.addEventListener('keydown',e=>{if(e.key==='Escape')toggle(false)},{signal})
  document.addEventListener('pointerdown',e=>{
    if(!box.hidden&&!box.contains(e.target)&&!button.contains(e.target))toggle(false)
  },{signal})
  return layers
}

export function mountAnatomy(host,refresh,{tension=true}={}){
  const $=selector=>host.querySelector(selector)
  host.innerHTML=`<div id="atlasOptions">
                <label title="仅切换肌肉底色，保留负荷计算和读数">解剖原色<input id="atlasColor" type="checkbox"></label>
              </div>
              <div id="tendonOptions">
                <label title="显示短发男性头部，切到骨骼视图可查看颅骨">头部外观<input id="headCover" type="checkbox" checked></label>
                <label title="浅色示意肌腱和腱膜区域，不代表张力，范围为近似值">肌腱与腱膜示意<input id="tendons" type="checkbox" checked></label>
              </div>
              <div id="linkOptions">
                <label title="沿肌肉和骨骼表面生成的局部三维连接，随动作变形，仅供示意">三维连接<select id="bridges" aria-label="三维肌腱连接">
                  <option value="on">融合显示</option>
                  <option value="only">单看连接</option>
                  <option value="off">隐藏</option>
                </select></label>
                <small id="linkHint" hidden>仅显示新增连接片和骨骼，肌腹已隐藏。</small>
              </div>
              <div id="connectiveOptions">
                <label title="显示模型已有的跟腱、髌韧带、髂胫束、胸腰筋膜、腹白线、屈肌支持带和足底长韧带">原生结缔组织<input id="connective" type="checkbox" checked></label>
              </div>
              <div data-surface></div>`
  const surface=mountSurface($('[data-surface]'),refresh)
  const controls={head:$('#headCover'),connective:$('#connective'),tendons:$('#tendons'),atlas:$('#atlasColor')}
  const bridges=$('#bridges')
  let onAtlas,preview
  function sync(){
    for(const [key,el] of Object.entries(controls))el.checked=prefs[key]
    bridges.value=prefs.bridges
  }
  sync()
  for(const [key,el] of Object.entries(controls))el.onchange=()=>{
    prefs[key]=el.checked
    if(key==='atlas')onAtlas?.()
    refresh()
  }
  bridges.onchange=()=>{
    prefs.bridges=bridges.value==='only'?'on':bridges.value
    refresh()
  }
  return {
    // A panel supplies its own selection. Anatomy, equipment and camera
    // preferences belong to the stage and survive a panel change.
    preview(meshes){preview=meshes},
    reset(){Object.assign(prefs,defaults);sync()},
    onAtlasChange(fn){onAtlas=fn},
    get atlas(){return prefs.atlas},
    clearAtlas(){prefs.atlas=controls.atlas.checked=false},
    colorMode(diff,missing=false){return muscleView({atlas:prefs.atlas,diff,missing})},
    apply(view,{mode,groups=[],study=null,targets=[],solo=false,visible=null}){
      if(preview){
        targets=preview
        if(mode==='focus'&&targets.length)visible=new Set(targets)
        if(mode==='muscles')visible=null
        study=null
        solo=false
      }
      const show=mode!=='bones'
      const settings={head:prefs.head,connective:prefs.connective,tendons:prefs.tendons,bridges:bridges.value}
      const state=view.layers(show?(tension||preview?'tension':'focus'):'bones',groups,study,surface(targets,show&&!solo),visible,settings)
      const only=!!state?.only
      $('#atlasOptions').hidden=(!tension&&!preview)||!show||only
      $('#tendonOptions').hidden=!show
      $('#linkOptions').hidden=!show||!prefs.tendons||!state?.available
      if(!state?.available&&bridges.value==='only')bridges.value=prefs.bridges
      $('#linkHint').hidden=!only
      $('#connectiveOptions').hidden=mode!=='muscles'||solo||only
      return {only}
    }
  }
}
