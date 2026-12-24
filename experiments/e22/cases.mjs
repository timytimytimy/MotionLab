// The native observer gets only the V63 rigid scene, its initial state and
// the test conditions. It constructs its own contact model and control law.
export const cases=[
 {},{loss:0},{loss:.1},{grip:.45},{mu:.06},{mu:.01},{mu:.01,grip:.45},
 {mu:.01,loss:0},{dt:.0005},{mu:.01,grip:.45,dt:.0005},{tc:.006},{tc:.01},
 {grip:0},{slope:0},{slope:-Math.PI/45}
]
