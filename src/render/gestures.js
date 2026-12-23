export function gestures(canvas,{zoom,pan,rotate,render}){
  canvas.onwheel = (e) => {
    e.preventDefault()
    zoom(Math.exp(e.deltaY * 0.001))
  }
  canvas.oncontextmenu = (e) => e.preventDefault()
  const points = new Map(),
    distance = () => {
      const [a, b] = [...points.values()]
      return Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)
    }
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId)
    points.set(e.pointerId, e)
  }
  canvas.onpointermove = (e) => {
    const prev = points.get(e.pointerId)
    if (!prev) return
    const before = points.size === 2 ? distance() : 0
    points.set(e.pointerId, e)
    if (before) {
      zoom(before / Math.max(distance(), 1))
      return
    }
    const x = e.clientX - prev.clientX,
      y = e.clientY - prev.clientY
    if (e.shiftKey || e.buttons === 2) {
      pan(x,y)
    } else {
      rotate(x,y)
    }
    render()
  }
  canvas.onlostpointercapture =
    canvas.onpointerup =
    canvas.onpointercancel =
      (e) => points.delete(e.pointerId)
}
