import buddy from '../../assets/cheers/yeah-buddy.mp3'
import baby from '../../assets/cheers/light-weight-baby.mp3'
import {createCheers,readVolume} from './cheers.js'

let storage
try{storage=window.localStorage}catch{}
const audio=createCheers([buddy,baby],{preferences:readVolume(storage)})

export function cheerControl($,icon,speak,toast,signal){
  const button=$('#cheer'),slider=$('#cheerVolume'),level=$('#cheerLevel')
  function paint(){
    const value=audio.enabled?audio.volume:0
    slider.value=value
    slider.style.setProperty('--v',value+'%')
    slider.setAttribute('aria-valuetext',value?value+'%':'静音')
    slider.title='喊声音量 '+value+'%'
    level.textContent=value+'%'
    button.classList.toggle('active',audio.enabled)
    button.setAttribute('aria-pressed',String(audio.enabled))
    button.title=audio.enabled?'静音':'恢复喊声 ('+audio.volume+'%)'
    button.innerHTML=icon(audio.enabled?'volume':'mute')
  }
  function save(){
    paint()
    try{storage?.setItem('motionlab.cheers',JSON.stringify({volume:audio.volume,muted:!audio.enabled}))}catch{}
  }
  function unavailable(){
    if(signal?.aborted)return
    audio.enable(false)
    paint()
    toast('无法播放喊声，请检查浏览器音频设置')
  }
  button.onclick=()=>{
    audio.enable(!audio.enabled).catch(unavailable)
    save()
  }
  slider.oninput=()=>{
    audio.setVolume(slider.valueAsNumber)?.catch(unavailable)
    paint()
  }
  slider.onchange=save
  paint()
  signal?.addEventListener('abort',audio.stop,{once:true})
  document.addEventListener('visibilitychange',()=>{if(document.hidden)audio.stop()},{signal})
  window.addEventListener('pagehide',audio.stop,{signal})
  return {
    stop:audio.stop,
    resume(){if(audio.enabled)audio.enable(true).catch(unavailable)},
    complete(){if(!document.hidden)audio.complete(speak).catch(unavailable)}
  }
}
