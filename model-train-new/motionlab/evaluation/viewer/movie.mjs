// Optional deterministic recording of a locally generated review. No video inputs.
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {createRequire} from 'node:module'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {existsSync} from 'node:fs'
const {chromium}=createRequire(import.meta.url)('playwright-core')
const dir=resolve(process.argv[2])
const dest=resolve(dir,'atg.mp4')
if(existsSync(dest))throw Error('Refusing to overwrite atg.mp4')
const browser=await chromium.launch({executablePath:process.env.CHROMIUM||undefined,
  headless:true,args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
try{
  const page=await browser.newPage({viewport:{width:1600,height:900}})
  page.on('pageerror',e=>console.error(e))
  await page.route(/^https?:/, route=>route.abort())
  const url=pathToFileURL(resolve(dir,'review.html'))
  url.searchParams.set('movie','1')
  await page.goto(url.href)
  await page.waitForFunction(()=>window.reviewReady)
  const end=await page.locator('#seek').evaluate(el=>+el.max)
  const bottom=await page.evaluate(()=>JSON.parse(document.getElementById('data').textContent).cases[0].bottom)
  const capture=async(t,a,style,caption)=>{
    await page.evaluate(values=>window.showFrame(...values),[t,a,style,caption])
    return page.screenshot({type:'png'})
  }
  const ff=spawn('ffmpeg',['-nostdin','-loglevel','error','-n','-framerate','25',
    '-f','image2pipe','-vcodec','png','-i','pipe:0','-an','-vcodec','libx264',
    '-preset','fast','-threads','4','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',dest],
    {stdio:['pipe','inherit','inherit']})
  const completed=once(ff,'exit')
  const emit=async frame=>{if(!ff.stdin.write(frame))await once(ff.stdin,'drain')}
  try{
    for(const [angle,layer,title] of [[42,'skin','01   斜前方'],[90,'skin','02   正面'],
          [0,'skin','03   侧面'],[22,'bone','04   原生骨骼']]){
      // One whole synchronized repetition at real speed. Keep the stand after ascent.
      for(let tick=0;tick<=end;tick+=4){
        const frame=await capture(tick,angle,layer,title)
        if(!tick)for(let i=0;i<8;i++)await emit(frame)
        await emit(frame)
      }
      await emit(await capture(end,angle,layer,title))
      console.log(title, 'complete')
    }
  }finally{ff.stdin.end()}
  const [code]=await completed
  if(code!==0)throw Error('ffmpeg exited '+code)
  for(const [name,angle,layer,title] of [['bottom',42,'skin','斜前方'],['side',0,'skin','侧面'],
          ['skeleton',22,'bone','原生骨骼']]){
    await capture(Math.round((bottom[0]+bottom[1])/2),angle,layer,title)
    await page.screenshot({path:resolve(dir,name+'.png')})
  }
}finally{await browser.close()}
