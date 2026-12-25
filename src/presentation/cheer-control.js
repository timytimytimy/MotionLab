import buddy from '../../assets/cheers/yeah-buddy.mp3'
import baby from '../../assets/cheers/light-weight-baby.mp3'
import {createCheers} from './cheers.js'

const audio=createCheers([buddy,baby])

export function cheerControl(button,icon,speak,toast,signal){
  function paint(){
    button.classList.toggle('active',audio.enabled)
    button.setAttribute('aria-pressed',String(audio.enabled))
    button.title=audio.enabled?'关闭动作完成喊声':'开启动作完成喊声'
    button.innerHTML=icon(audio.enabled?'volume':'mute')
  }
  function unavailable(){
    audio.enable(false)
    if(signal?.aborted)return
    paint()
    toast('无法播放喊声，请检查浏览器音频设置')
  }
  button.onclick=()=>{
    audio.enable(!audio.enabled).catch(unavailable)
    paint()
    if(audio.enabled)toast('已开启 · 每次动作结束随机播放一句')
  }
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
