from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit,ImageReader
from reportlab.lib.colors import HexColor
from pathlib import Path
import sys,json
s=json.load(open('scores.json'))
a,b=s.values()
A,B=a['all'],b['all']
c=Canvas('VisDrone-study.pdf',pagesize=(612,792))
c.setTitle('Small object detection in VisDrone | AI 375')
navy='#142E50';green='#00756B';body='#253D54'
def text(x,y,t,sz=10,color=body,bold=False):
    c.setFillColor(HexColor(color));c.setFont('Helvetica-Bold' if bold else 'Helvetica',sz)
    c.drawString(x,792-y,str(t))
def block(y,t,sz=10.6):
    for line in simpleSplit(t,'Helvetica',sz,524):
        text(44,y,line,sz);y+=sz*1.36
    assert y<764,y
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,792-y-h,w,h,fill=1,stroke=0)
def start(n,section,title):
    if n>1:c.showPage()
    rect(44,32,25,4,green)
    text(80,37,'AI 375    /    COMPUTER VISION                                      ASSIGNMENT 2     /     '+section,9,green,True)
    text(44,79,title,23,navy,True)
    rect(44,749,524,1,'#CDDBE6')
    text(44,768,'VISDRONE 2019    /    YOLOv8n                                     SMALL OBJECT DETECTION',8,navy,True)
    text(540,768,f'{n} / 6',9,green,True)
def sub(y,t):text(44,y,t,14,navy,True)
def table(y,rows,offsets,ht=23):
    for j,row in enumerate(rows):
        rect(44,y,524,ht,navy if j==0 else ('#EAF4F5' if j%2 else '#F6F8FB'))
        for i,cell in enumerate(row):text(52+offsets[i],y+ht*.65,cell,9.5,'#FFFFFF' if not j else body,i==0 or j==0)
        y+=ht
def photo(path,y,h):
    w0,h0=ImageReader(path).getSize();sc=min(524/w0,h/h0)
    c.drawImage(path,306-w0*sc/2,792-y-h0*sc,w0*sc,h0*sc)
def link(y,t,url):
    text(44,y,t,10,green,True);c.linkURL(url,(44,792-y-3,170 if y==700 else 568,792-y+11))
def pct(x):return f'{x*100:.2f}%' if x!=None else 'n/a'
start(1,'STUDY DESIGN','Small object detection from the air')
block(111,'Can a short fine-tuning run help YOLOv8n find distant people and vehicles? This experiment compares a COCO checkpoint with a copy adapted to aerial images. The main test is whether higher recall comes at a cost in false alarms.')
sub(187,'A separate split for each decision')
table(204,[['Source split','Available','Sample','Target boxes','Small boxes'],['Train','6,471','256','11,716','6,944'],['Validation','548','64','3,969','2,743'],['Test-dev','1,610','128','5,266','3,726']],[0,126,222,306,422])
block(318,'Sampling used seed 2026 without replacement inside each official split. All 448 image hashes were distinct. Only the training subset updated weights. Validation chose the checkpoint. The labeled test-dev subset supplied the final comparison.')
sub(390,'How the two label sets were aligned')
block(414,'VisDrone separates pedestrians from other people. Both map to person. Motor maps to motorcycle. Car, truck, bus and bicycle keep their names. The baseline retains its original COCO head. The adapted model learns six outputs. Comparing by class name avoids treating unrelated numeric IDs as equal.')
block(488,'Invalid boxes and unscored annotations were removed. Boxes were clipped to image boundaries and saved as normalized center coordinates, width and height. The model preserves aspect ratio with padding at inference. Both detectors use a 448 by 448 input.')
sub(562,'Training recipe')
table(580,[['Parameter','Value'],['Initial model','COCO-pretrained YOLOv8n, first 10 layers frozen'],['Schedule','5 epochs, 8 images per batch, 32 batches per epoch'],['Optimizer','AdamW, initial learning rate 0.0015, weight decay 0.0005'],['Augmentation','Mosaic until the final epoch, horizontal flips and scaling'],['Compute','AMD EPYC 9V74 CPU, PyTorch 2.15.0, Ultralytics 8.3.200']],[0,146])
start(2,'TEST RESULTS','Paired results on 128 unseen images')
rows=[['Test measure','COCO original','VisDrone adapted']]
for title,key in [('Precision','precision'),('Recall','recall'),('mAP at IoU 0.50','AP50'),('mAP at IoU 0.50 to 0.95','AP'),('Small-object AP','APsmall'),('Mean prediction time','ms'),('Frames per second','fps'),('Correct / false / missed','counts'),('Mean confidence of correct boxes','true_conf'),('Mean confidence of false alarms','false_conf')]:
    def value(d):
        if key=='counts':return ' / '.join(str(d['all'][k]) for k in ['tp','fp','miss'])
        if key in ['ms','fps']:return f'{d[key]:.2f}'+(' ms' if key=='ms' else '')
        return pct(d[key] if key in d else d['all'][key])
    rows.append([title,value(a),value(b)])
table(102,rows,[0,245,377])
photo('performance.png',374,147)
sub(550,'Reading the scores')
block(573,'Precision divides correct detections by all reported detections. Recall divides correct detections by all 5,266 targets. At confidence 0.25, a box must match an unused target of the same class at intersection over union (IoU) of at least 0.50. A second box on that target counts as a false alarm.')
block(637,'COCO evaluation uses the ranked predictions down to confidence 0.001. It averages precision over recall levels and categories. The stricter measure averages ten IoU thresholds in steps of 0.05. Non-maximum suppression uses IoU 0.65 and a 300-box cap. Scoring keeps up to 100 per class per image.')
block(708,'Timing includes preprocessing, forward pass and suppression after three warm-ups. The models alternate order at batch one. Disk reads are excluded. FPS equals 1,000 divided by mean milliseconds.',9.4)
start(3,'ERROR ANALYSIS','Where fine-tuning helped and failed')
sub(115,'Small targets remained difficult')
block(138,'Of 5,266 targets, 3,726 occupied fewer than 1,024 pixels in their original images. At confidence 0.25 the baseline found 13 of them (0.35%) and the adapted detector found 77 (2.07%). The latter still missed 3,649. COCO small AP rose from 0.27% to 0.45%. Its area range includes the 1,024 boundary.')
sub(218,'The gain concentrated in cars')
rows=[['Category','Targets','Correct, O / A','False, O / A','Small hits, O / A']]
for label,r in a['classes'].items():
    z=b['classes'][label]
    rows.append([label.capitalize(),r['gt']]+[f'{r[k]} / {z[k]}' for k in ('tp','fp','small_hits')])
table(234,rows,[0,100,174,287,392])
block(414,'O = original, A = adapted. Counts use IoU 0.50 and confidence 0.25. A zero means no matches at this cutoff.',9.2)
block(451,'Matched cars increased by 317 while matched people fell by 28. Small-person matches actually rose from 7 to 24, so the decline came from larger people. Cars accounted for 551 of 588 false alarms. Cars also made up 5,693 of 11,716 training boxes. Class imbalance is a plausible contributor, but this run cannot isolate its effect.')
sub(541,'What happened in crowded scenes?')
block(565,'The 32 test frames with the most retained boxes contained 2,877 targets. Correct detections rose from 111 to 165. Recall improved from 3.86% to 5.74%, while precision dropped from 66.47% to 48.82%. False alarms rose from 56 to 173. The adapted model helps find candidates but needs more manual review.')
sub(653,'Confidence is not a guarantee')
block(677,'Correct boxes averaged 47.09% confidence before training and 48.20% afterward. False alarms averaged 37.49% and 36.40%. These means do not show calibration. A deployment threshold should be chosen on validation data with an explicit cost for missed objects and false alerts.')
start(4,'LEARNING CURVES','What changed over five epochs')
photo('losses.png',108,150)
block(268,'Blue shows training and green shows validation. Box loss measures localization error. Classification loss penalizes incorrect class scores. Distribution focal loss measures how well the model estimates the distance to each box edge.',9.8)
table(333,[['Epoch','Val. box loss','Val. class loss','Val. mAP50','Val. mAP50-95'],['1','2.176','2.563','4.23%','2.21%'],['2','2.048','2.358','6.96%','3.59%'],['3','2.115','1.889','7.69%','3.55%'],['4','2.004','1.772','9.14%','4.46%'],['5','1.972','1.735','9.55%','4.78%']],[0,69,183,292,399])
sub(502,'Checkpoint selection')
block(525,'Epoch five produced the highest validation mAP50-95. Its weights were retained as best.pt. The classification loss on the training set rose in the last epoch as mosaic augmentation ended. Validation classification loss continued to fall. Five epochs provide limited evidence about convergence.')
sub(608,'Why test performance is lower')
block(632,'Validation mAP50 reached 9.55%, versus 4.24% on test-dev. The checkpoint was selected on validation. Different scenes and the two evaluation implementations can also affect the gap. It cannot be attributed to overfitting alone.')
block(697,'The CPU test took 45.51 ms versus 295.65 ms per image. These are total prediction times at a low confidence floor. The timing does not isolate how much time each model spent suppressing candidate boxes.',9.8)
test=[r for r in json.load(open('selection.json')) if r['split']=='test-dev']
chosen=json.load(open('examples/indices.json'))
def example(n,y):
    i=chosen[n-1]
    v,w=a['images'][i],b['images'][i]
    text(44,y,f"{n}    {Path(test[i]['file']).name}     /     {v['gt']} targets",10,navy,True)
    for x,t in zip([44,221,396],['Ground truth','Original','Adapted']):text(x,y+17,t,9,green,True)
    photo(f'examples/{n}.jpg',y+24,123)
    block(y+162,f"Correct detections changed from {v['tp']} to {w['tp']}. False alarms changed from {v['fp']} to {w['fp']}.",10)
start(5,'MATCHED IMAGES','The same scenes under both models')
block(106,'Yellow outlines mark the reference boxes. Blue and green show predictions at confidence 0.25 or higher. The examples folder contains each view at its source resolution. Labels on predictions show the class and confidence.',9.8)
example(1,164);example(2,352);example(3,540)
start(6,'INTERPRETATION','Crowded scenes and conclusions')
example(4,108);example(5,290)
block(470,'Examples span the 10th to 90th percentiles of target count among 66 frames where both detectors fired. These illustrations exclude empty predictions. The metrics include all 128 images.',9.3)
sub(520,'Real-time video demonstration')
block(541,'FFmpeg paced an OpenCV recording at 10 frames per second. The detector processed all 180 frames in the 18-second output. The overlay reports instantaneous prediction speed at confidence 0.15. Some people are labeled as cars. This ground-level replay demonstrates the pipeline, not webcam capture or a second accuracy test.',9.8)
sub(612,'Conclusion')
block(634,'Fine-tuning found more small targets but produced 468 extra false positives. The six-class sample excludes some vehicles and does not mask ignored regions, so unmatched boxes can inflate errors. A useful next experiment would compare higher resolution and more balanced sampling across several seeds.',9.8)
link(700,'VisDrone dataset','https://github.com/VisDrone/VisDrone-Dataset')
for x,t,u in [(195,'YOLOv8 weights','https://github.com/ultralytics/assets/releases/tag/v8.3.0'),(370,'OpenCV video source','https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi')]:
    text(x,700,t,10,green,True);c.linkURL(u,(x,89,x+140,104))
url=sys.argv[1] if len(sys.argv)>1 else 'https://github.com/Qandeel-Imran/cv-assigment-2-'
link(726,url,url)
c.save()
