// Minimal independent renderer: no Three.js, DOM, mesh or solver imports.
// Orthographic view along the Z axis. Accepts a deserialized MotionFrame.
export function stickFigure(frame) {
  if (frame.schema!=='motionlab.frame/1') throw Error('姿态版本不兼容')
  const segments=[]
  for (const joint of Object.values(frame.joints)) {
    if (!joint.parent) continue
    segments.push([frame.joints[joint.parent].world,joint.world,'#24384c'])
  }
  const bar=frame.equipment.bar
  if (bar) {
    const [x,y]=bar.position, half=bar.dimensions.length/2
    segments.push([[x-half,y],[x+half,y],'#f06420'])
  }
  const points=segments.flatMap(([a,b])=>[a,b])
  const xs=points.map(v=>v[0]), ys=points.map(v=>v[1])
  const left=Math.min(...xs)-.08,top=Math.max(...ys)+.08
  const width=Math.max(...xs)-left+.08, height=top-Math.min(...ys)+.08
  const lines=segments.map(([[x,y],[u,v],color])=>
    `<line x1="${+x}" y1="${-y}" x2="${+u}" y2="${-v}" stroke="${color}"/>`)
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${left} ${-top} ${width} ${height}" stroke-width=".012" stroke-linecap="round">${lines.join('')}</svg>`
}
