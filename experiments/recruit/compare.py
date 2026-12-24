"""Run from repo root, passing baseline JSON and reference JSON."""
import csv,json,sys
from pathlib import Path
folder=Path('experiments/recruit')
poses=json.loads(Path('experiments/sections/v54.json').read_text())
old,current=[json.loads(Path(name).read_text()) for name in sys.argv[1:]]
hip=[('臀大肌',0,3),('臀中肌',3,6),('臀小肌',6,9),('大收肌',9,13),('长短收肌',13,15),
     ('髂腰肌',15,17),('梨状肌',17,18),('腘绳肌',18,21),('股直肌',21,22),('股薄肌',22,23),('缝匠肌',23,24),('阔筋膜张肌',24,25)]
with (folder/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('动作 腰屈° 胸屈° 部位 项目 单位 V55平方 V56平方 变化 V56躯干立方'.split())
    for pose,b,a in zip(poses,old,current,strict=True):
        def emit(site,name,get,unit='Nm'):
            x,y,z=map(get,(b,a,a['cube']))
            writer.writerow(['传统' if pose['id']=='deadlift' else '相扑',pose['L'],pose['T'],site,name,unit,*[round(n,4) for n in (x,y,y-x,z)]])
        for name,i,j in hip:
            for key,title in [('hipAct','主动'),('hipPass','被动')]:
                emit('单髋',name+title,lambda v:sum(v[key][i:j]))
            emit('单髋',name+'合计',lambda v:sum(v['hipAct'][i:j])+sum(v['hipPass'][i:j]))
        emit('单髋','总伸髋',lambda v:sum(v['hipAct'])+sum(v['hipPass']))
        for k,site in enumerate(['L5/S1','L4/L5','T12/L1','T8/T9']):
            for n,name in enumerate(['竖脊肌','腰方肌','腹直肌','腹内斜肌','腹外斜肌','多裂肌']):
                emit(site,name,lambda v:v['momentsByGroup'][k][n])
                emit(site,name+'剪切',lambda v:v['shearByGroup'][k][n],'N')
            emit(site,'腹压',lambda v:v['air'][k])
            emit(site,'被动组织',lambda v:v['passive'][k])
            emit(site,'总伸展',lambda v:sum(v['momentsByGroup'][k])+v['passive'][k]+v['air'][k])
        for i,name in enumerate(['L4/L5压缩','L4/L5剪切','单侧竖脊肌','单侧臀大肌主动']):
            emit('汇总',name,lambda v:v['new'][i],'N')
