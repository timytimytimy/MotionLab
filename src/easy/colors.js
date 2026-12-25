import {neutral,forceTint,relativeTint} from '../render/palette.js'

export function displayTint(a,b,{reference=false,absolute=true,arm=false}={}){
 if(!reference&&!absolute)return relativeTint(a,b)
 const value=reference?a:b
 return Number.isFinite(value)?forceTint(value/(arm?300:3500)):neutral
}
