"""Prepare an independent, seeded VisDrone sample, then adapt the detector."""
from pathlib import Path
import hashlib,random,zipfile,json,yaml,torch
from PIL import Image
from ultralytics import YOLO
seed=2026
labels=['car','person','truck','bus','motorcycle','bicycle']
target={4:0,1:1,2:1,6:2,9:3,10:4,3:5}
size=448
def prepare():
    rng=random.Random(seed)
    records=[]
    for subset,n in [('train',256),('val',64),('test-dev',128)]:
        with zipfile.ZipFile(subset+'.zip') as archive:
            files=sorted(x for x in archive.namelist() if '/images/' in x and x.endswith('.jpg') and not Path(x).name.startswith('.'))
            print(subset,len(files))
            for folder in ['images','labels']:
                Path('dataset',folder,subset).mkdir(exist_ok=True,parents=True)
            for name in rng.sample(files,n):
                path=Path('dataset/images',subset,Path(name).name)
                path.write_bytes(archive.read(name))
                W,H=Image.open(path).size
                raw=archive.read(name.replace('/images/','/annotations/')[:-4]+'.txt')
                boxes=[]; lines=[]
                for line in raw.decode('utf-8-sig').splitlines():
                    if not line.strip():continue
                    x,y,w,h,score,cls=map(int,line.split(',')[:6])
                    if score!=1 or cls not in target: continue
                    l,t,r,b=max(x,0),max(y,0),min(W,x+w),min(H,y+h)
                    if l>=r or t>=b:continue
                    boxes.append([target[cls],l,t,r-l,b-t])
                    lines.append(f'{target[cls]} {(l+r)/(2*W):.9f} {(t+b)/(2*H):.9f} {(r-l)/W:.9f} {(b-t)/H:.9f}')
                Path('dataset/labels',subset,path.stem+'.txt').write_text('\n'.join(lines))
                records.append(dict(split=subset,file=str(path),sha=hashlib.sha256(path.read_bytes()).hexdigest(),width=W,height=H,boxes=boxes))
    assert len(set(r['sha'] for r in records))==len(records)
    Path('selection.json').write_text(json.dumps(records))
    Path('dataset.yaml').write_text(yaml.safe_dump(dict(path=str(Path('dataset').resolve()),train='images/train',val='images/val',test='images/test-dev',names=labels)))
if __name__=='__main__':
    prepare()
    torch.set_num_threads(6)
    model=YOLO('yolov8n.pt')
    model.train(data='dataset.yaml',epochs=5,freeze=10,batch=8,device='cpu',workers=0,imgsz=size,
                optimizer='AdamW',lr0=.0015,warmup_epochs=1,seed=seed,close_mosaic=1,
                project=str(Path('run').resolve()),name='adapt',exist_ok=True,plots=True)
