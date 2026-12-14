"""Paired CPU inference, followed by COCO evaluation on saved detections."""
from train import labels,size,Path,torch,json,YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import cv2,numpy as np,time,sys,gzip
from collections import Counter
torch.set_num_threads(5)
test=[r for r in json.load(open('selection.json')) if r['split']=='test-dev']
models=['Original','Adapted']
if '--rescore' not in sys.argv:
    nets=[YOLO('yolov8n.pt'),YOLO('best.pt')]
    assert list(nets[1].names.values())==labels
    args=dict(device='cpu',verbose=False,imgsz=size,rect=False,conf=.001,iou=.65,max_det=300)
    predictions=[[],[]];timings=[[],[]]
    for net in nets:
        for _ in range(3):net.predict(np.zeros((size,size,3),np.uint8),**args)
    for i,row in enumerate(test):
        img=cv2.imread(row['file'])
        for k in [i%2,1-i%2]:
            t=time.perf_counter()
            result=nets[k].predict(img,**args)[0]
            timings[k].append(1000*(time.perf_counter()-t))
            for x,y,x2,y2,score,cl in result.boxes.data.tolist():
                label=result.names[int(cl)]
                if label in labels:
                    predictions[k].append(dict(image_id=i,category_id=labels.index(label)+1,score=score,bbox=[x,y,x2-x,y2-y]))
    with gzip.open('detections.json.gz','wt') as f:json.dump(predictions,f)
    Path('latency.json').write_text(json.dumps(timings))
predictions=json.load(gzip.open('detections.json.gz','rt'))
timings=json.load(open('latency.json'))
gt=COCO()
objects=[]
for i,row in enumerate(test):
    for cat,x,y,w,h in row['boxes']:
        objects.append(dict(image_id=i,id=len(objects)+1,category_id=cat+1,bbox=[x,y,w,h],iscrowd=0,area=w*h))
gt.dataset={'info':{},'images':[dict(id=i,file_name=r['file'],width=r['width'],height=r['height']) for i,r in enumerate(test)],
            'annotations':objects,'categories':[dict(id=i+1,name=s) for i,s in enumerate(labels)]}
gt.createIndex()
dense=sorted(range(len(test)),key=lambda i:-len(test[i]['boxes']))[:32]
summary={}
for name,det,ms in zip(models,predictions,timings):
    ev=COCOeval(gt,gt.loadRes(det),'bbox')
    ev.evaluate();ev.accumulate();ev.summarize()
    report=dict(AP50=ev.stats[1],AP=ev.stats[0],APsmall=ev.stats[3],ms=np.mean(ms),fps=1000/np.mean(ms))
    # Select all-area entries at IoU .50. COCO matches by descending confidence.
    entries=[a for a in ev.evalImgs if a and a['aRng']==ev.params.areaRng[0]]
    def measure(rows):
        count=small=hit=tiny=0
        good=[];bad=[]
        for a in rows:
            count+=len(a['gtIds'])
            small+=sum(gt.anns[j]['area']<1024 for j in a['gtIds'])
            for score,j in zip(a['dtScores'],a['dtMatches'][0]):
                if score<.25:break
                if j:
                    good.append(score);hit+=1;tiny+=int(gt.anns[int(j)]['area']<1024)
                else:bad.append(score)
        return dict(gt=count,tp=hit,fp=len(bad),miss=count-hit,precision=hit/max(1,hit+len(bad)),recall=hit/max(1,count),
                    small=small,small_hits=tiny,true_conf=np.mean(good) if good else None,false_conf=np.mean(bad) if bad else None)
    report['all']=measure(entries)
    report['dense']=measure([a for a in entries if a['image_id'] in dense])
    report['classes']={l:measure([a for a in entries if a['category_id']==i+1]) for i,l in enumerate(labels)}
    report['images']=[measure([a for a in entries if a['image_id']==i]) for i in range(len(test))]
    summary[name]=report
    print(name,report['all'],report['dense'])
Path('scores.json').write_text(json.dumps(summary,indent=2))
