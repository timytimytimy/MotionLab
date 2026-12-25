import {surfaceLayer} from '../render/surface.js'

// Shared across mounts in this tab. Motion presets never reset a display preference.
let manual=null
export function mountSurface(host,refresh){
  host.innerHTML=`<div id="surfaceOptions" hidden>
                <div class="row">
                  <label for="surfaceAlpha">表层不透明度</label>
                  <output id="surfaceValue" for="surfaceAlpha"></output>
                  <button id="surfaceAuto" aria-pressed="true" title="自动淡化遮挡所选肌肉的表层">自动</button>
                </div>
                <input id="surfaceAlpha" type="range" min="0" max="100" step="1" value="50">
                <small id="surfaceNote"></small>
              </div>`
  const el=id=>host.querySelector('#surface'+id)
  const alpha=el('Alpha'),auto=el('Auto')
  alpha.oninput=()=>{manual=alpha.valueAsNumber/100;refresh()}
  auto.onclick=()=>{manual=null;refresh()}
  return (targets=[],enabled=true)=>{
    el('Options').hidden=!enabled
    if(!enabled)return null
    const surface=surfaceLayer(targets,manual)
    const value=Math.round(surface.opacity*100)
    alpha.value=value
    alpha.style.setProperty('--v',value+'%')
    el('Value').textContent=value+'%'
    auto.setAttribute('aria-pressed',String(manual===null))
    el('Note').textContent=manual!==null?'手动调节 · 切换动作时保留':'选择深层肌肉时自动淡化遮挡部位'
    return surface
  }
}
