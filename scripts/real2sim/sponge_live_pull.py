import base64,json,sys,subprocess,time,os
from pathlib import Path
remote,run=sys.argv[1:]
while True:
    try:
        result=subprocess.run(remote.split()+[f"cd {run} && python3 export.py"],timeout=20,check=True,stdout=subprocess.PIPE)
        data=json.loads(result.stdout)
        for k,v in data.pop('frames').items():
            if not all(i.isdecimal() for i in k.split('-')):continue
            Path('new.tmp').write_bytes(base64.b64decode(v))
            os.replace('new.tmp',k+'.jpg')
        data['videos']=[f.stem for f in Path('.').glob('*.mp4')]
        Path('new.tmp').write_text(json.dumps(data))
        os.replace('new.tmp','metrics.json')
        if data['state']!='Running' and Path('../render.done').exists():break
    except Exception as exc:print(time.ctime(),exc,flush=True)
    time.sleep(10)
