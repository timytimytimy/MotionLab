import {navigation} from './navigation.js'
import {start} from '../main.js'
import {mountStandard} from './standard.js'

// All packages are local, trusted build inputs. A URL only selects a registered id.
export function run(packages,defaultId){
  const byId=new Map(packages.map(pkg=>[pkg.motion.id,pkg]))
  const style=document.createElement('style')
  document.head.append(style)
  const drafts=new Map()
  let current,controller
  function mount(){
    const id=new URLSearchParams(location.hash.slice(1)).get('motion')
    const pkg=byId.get(id)??byId.get(defaultId)
    if(current===pkg)return
    controller?.abort()
    controller=new AbortController()
    current=pkg
    document.body.classList.remove('inspecting')
    document.body.dataset.motion=pkg.motion.id
    document.title='MotionLab · '+pkg.motion.name
    style.textContent=pkg.css
    document.body.innerHTML=pkg.html
    try{
      navigation(packages,pkg.motion,controller.signal)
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
