import {assemble} from './prepared.js'
export {prepared} from './prepared.js'
import {openModel} from '../../../../packages/adapter-opensim/runtime.js'
import setup from './setup.json' with {type:'json'}
import shoulderSpec from '../../bench/wasm/model.json' with {type:'json'}
const names=items=>items.map(x=>x.name)
export async function create(spine,arm,wasmBinary,compiled){
 const {poses,gravity}=setup
 const core=compiled?null:await openModel({spec:{...setup.spec,bodies:[...names(gravity),'torso','torso']},xml:spine,wasmBinary})
 const shoulder=await openModel({spec:{...shoulderSpec,gravity:[0,0,0],bodies:[...names(poses.high.gravity),'hand','scapula']},xml:arm,wasmBinary})
 return assemble(core,shoulder,compiled)
}
