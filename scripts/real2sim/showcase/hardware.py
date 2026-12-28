"""Align Karma camera frames with monotonic command timestamps and export silent replays."""
from pathlib import Path
import json, subprocess, sys
import av
import numpy as np
import pyarrow.parquet as pq

out = Path('outputs/showcase/media/real')
model = sys.argv[1]
name = {'base':'spongerl-base-20261226-235543','update6':'spongerl-grpo-u6-20261226-234115'}[model]
d = Path.home()/'karma/rollouts'/name
t = pq.read_table(d/'data').sort_by('index')
meta=json.loads((d/'openpi_control_rollouts.json').read_text())
ticks=[]
for line in (d/'chunk_trace.jsonl').read_text().splitlines():
    event=json.loads(line)
    if event['ev']=='episode': ticks.append([])
    if event['ev']=='tick': ticks[-1].append(event)
def video(camera):
    with av.open(str(next((d/'videos'/('observation.images.'+camera)).rglob('*.mp4')))) as src:
        for frame in src.decode(video=0):
            yield frame
top,left,right=map(video,['top','left_wrist','right_wrist'])
allrows=[]
for i,ep in enumerate(ticks):
    idx=t['episode_index'].to_numpy()==i
    a=np.array(t['action'].to_pylist())[idx]
    a[:,[6,13]]=1-a[:,[6,13]]
    b=np.array([r['cmd'] for r in ep])
    j=0
    times=[]
    for row in a:
        while j<len(b) and max(abs(row-b[j]))>1e-5: j+=1
        assert j<len(b)
        times.append(ep[j]['t']-ep[0]['t'])
        j+=1
    assert j==len(ep)
    filename=out/f'{model}-{i+1}.mp4'
    params=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-s','1280x900','-r','30','-i','-','-an','-c:v','libx264','-threads','4','-crf','21','-preset','veryfast','-g','30','-pix_fmt','yuv420p','-movflags','+faststart',str(filename)]
    image=np.full((900,1280,3),[14,24,33],np.uint8)
    frames=0
    with subprocess.Popen(params,stdin=subprocess.PIPE) as enc:
        for k,time in enumerate(times):
            image[:540,160:1120]=next(top).to_ndarray(width=960,height=540,format='rgb24')
            for x,vid in [(0,left),(640,right)]:
                image[540:,x:x+640]=next(vid).to_ndarray(width=640,height=360,format='rgb24')
            until=round(times[k+1]*30) if k+1<len(times) else round(time*30)+1
            buf=image.tobytes()
            while frames<until:
                enc.stdin.write(buf)
                frames+=1
    assert enc.returncode==0
    info=meta['episodes'][i]
    allrows.append(dict(success=info['success'],manual=info['aborted'],duration=round(frames/30,3),frames=len(a)))
    print(filename,allrows[-1],flush=True)
assert all(next(v,None) is None for v in [top,left,right])
(out/f'{model}.json').write_text(json.dumps(allrows))
