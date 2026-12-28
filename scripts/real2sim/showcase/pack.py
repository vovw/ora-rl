"""Package selected, anonymous benchmark fields for the static Hugging Face Space."""
import json,shutil,subprocess,sys
from pathlib import Path
import numpy as np
root=Path('outputs/traced/spongebench-30-v2-fixed')
out=Path('outputs/showcase')
models=['base','update6']
rows=json.loads((root/'scenes.json').read_text())['scenes']
def read(p):
    return json.loads(p.read_text())
def poster(file):
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(file),'-frames:v','1','-q:v','3',str(file.with_suffix('.jpg'))],check=True)
if 'sim' in sys.argv:
    data=[]
    results=[read(root/m/'results.json') for m in models]
    for row,a,b in zip(rows,*results,strict=True):
        info={k:row[k] for k in ['id','seed','left','right','total','visible']}
        for m,r in zip(models,[a,b]):
            assert r['layout']==row and r['fixed_box']
            src=root/m
            target=out/'media/sim'/f"{m}-{r['id']}.mp4"
            shutil.copyfile(src/(r['id']+'.mp4'),target)
            poster(target)
            entries=[json.loads(l) for l in (src/r['trace_file']).read_text().splitlines()]
            assert len(entries)==r['physics_requests']
            for e in entries:
                assert e['model']==m and e['scene']==r['id']
                assert not any(k in json.dumps(e) for k in ['/home/','192.168.','hf_'])
            shutil.copyfile(src/r['trace_file'],target.with_suffix('.jsonl'))
            info[m]={k:r[k] for k in ['success','strict_success','count','reward','stop','text_turns']}
            info[m]['duration']=r['sim_seconds']
            with np.load(src/f"ep-{r['episode']}"/'trace.npz') as trace:
                flags=trace['inside'].sum(axis=1)
                info[m]['progress']=[[0,0,0]]+[[round((j+1)/30,3),int(x),round(float(trace['reward'][j]),3)] for j,x in enumerate(flags) if j==0 or x!=flags[j-1] or trace['reward'][j]!=trace['reward'][j-1]]
        data.append(info)
    (out/'sim.json').write_text(json.dumps(data))
    shutil.copyfile(root/'paired.csv',out/'paired.csv')
    shutil.copyfile(root/'summary.json',out/'summary.json')
if 'real' in sys.argv:
    data=[]
    for i in range(1,6):
        info=dict(id=str(i),left=[2,2,2,1,3][i-1],right=[2,2,2,3,3][i-1],total=6 if i==5 else 4)
        for m in models:
            info[m]=read(out/f'media/real/{m}.json')[i-1]
            poster(out/f'media/real/{m}-{i}.mp4')
        data.append(info)
    (out/'real.json').write_text(json.dumps(data))
