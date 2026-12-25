import {mountEasy,modeControl} from '../easy/ui.js'
import {library} from '../easy/scenarios.js'
import {navigation} from './navigation.js'
import {start} from '../main.js'
import {mountStandard} from './standard.js'

// All packages are local, trusted build inputs. A URL only selects a registered id.
export function run(packages,defaultId){
  const byId=new Map(packages.map(pkg=>[pkg.motion.id,pkg]))
  const style=document.createElement('style')
  document.head.append(style)
  const drafts=new Map()
  const easyStates=new Map()
  let current,controller,mode
  try{mode=localStorage.getItem('motionlab.ui')}catch{}
  function switchMode(next){
    if(next===mode)return
    try{localStorage.setItem('motionlab.ui',next)}catch{}
    mode=next
    const id=current.motion.id
    current=null
    mount(id)
  }
  function mount(forced){
    const id=typeof forced==='string'?forced:new URLSearchParams(location.hash.slice(1)).get('motion')
    const pkg=byId.get(id)??byId.get(defaultId)
    if(current===pkg)return
    controller?.abort()
    controller=new AbortController()
    current=pkg
    document.body.classList.remove('inspecting')
    document.body.dataset.motion=pkg.motion.id
    document.title='MotionLab · '+pkg.motion.name
    const key=pkg.motion.id
    const easy=mode!=='pro'&&!!library[key]
    document.body.dataset.ui=easy?'easy':'pro'
    style.textContent=easy?'':pkg.css
    if(easy){
      document.body.innerHTML=''
      mountEasy(pkg,packages,controller.signal,easyStates,(params,chosen)=>{
        const prior=drafts.get(key)
        if(chosen||!prior||prior.preset.startsWith('easy-'))drafts.set(key,params)
        switchMode('pro')
      })
      return
    }
    document.body.innerHTML=pkg.html
    try{
      navigation(packages,pkg.motion,controller.signal)
      if(library[key])document.querySelector('header .version').replaceWith(modeControl('pro',switchMode))
      start(pkg.motion,pkg.mount??mountStandard,{
        drafts,equipment:pkg.equipment, signal:controller.signal,
        switchMotion:key=>{
          if(byId.has(key))location.hash='motion='+key
        }
      })
    }catch(error){
      controller.abort()
      current=null
      throw error
    }
  }
  window.addEventListener('hashchange',mount)
  mount()
}
