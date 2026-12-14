import matplotlib.pyplot as plt
import numpy as np,json,cv2,gzip,csv
from pathlib import Path
from train import labels
s=json.load(open('scores.json'))
a,b=s.values()
colors=['#24426a','#008474']
fig,axs=plt.subplots(1,2,figsize=(10,2.7),layout='constrained')
for ax,keys,title in zip(axs,[['precision','recall'],['AP50','AP','APsmall']],['At confidence 0.25','Across confidence thresholds']):
    for i,(model,row) in enumerate(s.items()):
        values=[100*(row[k] if k in row else row['all'][k]) for k in keys]
        bars=ax.bar(np.arange(len(keys))+.35*(i-.5),values,.34,color=colors[i],label=model)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    ax.set_xticks(range(len(keys)),['Precision','Recall'] if len(keys)==2 else ['mAP50','mAP50-95','Small AP'])
    ax.set_ylabel('Percent');ax.set_title(title,loc='left',fontsize=11)
    ax.set_ylim(0,ax.get_ylim()[1]*1.22);ax.spines[['top','right']].set_visible(False)
axs[0].legend(frameon=False,loc='upper right',fontsize=8)
plt.savefig('performance.png',dpi=200)
history=list(csv.DictReader(open('run/adapt/results.csv')))
fig,axes=plt.subplots(1,3,figsize=(10,2.6),layout='constrained')
for ax,key,title in zip(axes,['box','cls','dfl'],['Box regression','Classification','Distribution focal loss']):
    for i,p in enumerate(['train','val']):
        ax.plot(range(1,6),[float(r[p+'/'+key+'_loss']) for r in history],color=colors[i],marker='o',label=p)
    ax.set_title(title,loc='left',fontsize=11);ax.set_xticks(range(1,6));ax.set_xlabel('Epoch');ax.spines[['top','right']].set_visible(False)
axes[0].legend(frameon=False)
plt.savefig('losses.png',dpi=200)
test=[r for r in json.load(open('selection.json')) if r['split']=='test-dev']
pred=json.load(gzip.open('detections.json.gz','rt'))
Path('examples').mkdir(exist_ok=True)
# Spread the illustrated cases across annotation counts among paired nonempty views.
eligible=[i for i in range(len(test)) if all(sum(r['images'][i][k] for k in ['tp','fp']) for r in [a,b])]
eligible.sort(key=lambda i:len(test[i]['boxes']))
print('eligible',len(eligible))
chosen=[eligible[int((len(eligible)-1)*q)] for q in [.1,.3,.5,.7,.9]]
json.dump(chosen,open('examples/indices.json','w'))
for n,i in enumerate(chosen,1):
    row=test[i];base=cv2.imread(row['file']);panels=[]
    for j,title in enumerate(['Annotations','Original','Adapted']):
        im=base.copy()
        boxes=[(c,xy,'') for c,*xy in row['boxes']] if j==0 else [(d['category_id']-1,d['bbox'],f" {d['score']:.2f}") for d in pred[j-1] if d['image_id']==i and d['score']>=.25]
        col=[(10,225,255),(255,170,60),(90,255,85)][j]
        for c,(x,y,w,h),score in boxes:
            x,y,w,h=map(round,(x,y,w,h))
            cv2.rectangle(im,(x,y),(x+w,y+h),col,2)
            if score:
                msg=labels[c]+score
                for color,thick in [((0,0,0),3),(col,1)]:cv2.putText(im,msg,(x,max(15,y-4)),0,.48,color,thick,cv2.LINE_AA)
        cv2.imwrite(f'examples/{n}-{title}.jpg',im)
        panels.append(im)
    cv2.imwrite(f'examples/{n}.jpg',np.hstack(panels))
    print(i,row['file'],a['images'][i],b['images'][i])
