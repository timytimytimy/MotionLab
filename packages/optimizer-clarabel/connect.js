import {initSync} from '../../vendor/clarabel/clarabel.mjs'
let ready=false
export function connect(bytes){
 if(ready)return true
 if(!bytes&&typeof STATIC_WASM!=='undefined')bytes=Uint8Array.from(atob(STATIC_WASM),c=>c.charCodeAt(0))
 if(bytes){initSync({module:bytes});ready=true}
 return ready
}
