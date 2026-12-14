"""Read 180 actual frames from a paced 10 Hz FFmpeg video stream."""
import cv2,torch,subprocess,time,json
from ultralytics import YOLO
import numpy as np
torch.set_num_threads(5)
model=YOLO('best.pt')
opts=dict(imgsz=448,conf=.15,device='cpu',verbose=False,rect=False,iou=.65)
W,H=768,576
model.predict(np.zeros((H,W,3),np.uint8),**opts)
stream=subprocess.Popen('ffmpeg -loglevel error -re -i video.avi -frames:v 180 -s 768x576 -pix_fmt bgr24 -f rawvideo pipe:1'.split(),stdout=subprocess.PIPE)
writer=subprocess.Popen('ffmpeg -loglevel error -y -f rawvideo -s 768x576 -pix_fmt bgr24 -r 10 -i pipe:0 -c:v libx264 -threads 2 -preset veryfast -pix_fmt yuv420p -movflags +faststart VisDrone-demo.mp4'.split(),stdin=subprocess.PIPE)
history=[]
start=time.perf_counter()
for idx in range(180):
    data=stream.stdout.read(W*H*3)
    assert len(data)==W*H*3
    frame=np.frombuffer(data,np.uint8).reshape(H,W,3).copy()
    t=time.perf_counter()
    output=model.predict(frame,**opts)[0]
    elapsed=time.perf_counter()-t
    history.append(dict(frame=idx,ms=elapsed*1000,boxes=output.boxes.data.tolist()))
    view=output.plot(line_width=2,font_size=12)
    cv2.rectangle(view,(0,0),(W,35),(50,33,12),-1)
    cv2.putText(view,f'YOLOv8n   |   VisDrone   |   {1/elapsed:.1f} inference FPS   |   {idx/10:04.1f} s',(14,24),0,.6,(255,255,255),1,cv2.LINE_AA)
    writer.stdin.write(view.tobytes())
print('Capture time',time.perf_counter()-start,'frames with detections',sum(bool(x['boxes']) for x in history))
writer.stdin.close()
assert writer.wait()==0 and stream.wait()==0
json.dump(history,open('stream.json','w'))
