"""YOLOv8n COCO. Accept a static [1,3,640,640] end-to-end ONNX export without NMS."""
import cv2
import numpy as np

class V8:
    def __init__(self, path, person_floor=0.12, ball_floor=0.18):
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.thresholds = {0:person_floor, 32:ball_floor}

    def __call__(self, image):
        h,w=image.shape[:2]
        scale = min(640/w,640/h)
        sw,sh=round(scale*w),round(scale*h)
        left,top=(640-sw)//2,(640-sh)//2
        frame=np.full((640,640,3),114,np.uint8)
        frame[top:top+sh,left:left+sw]=cv2.resize(image,(sw,sh))
        self.net.setInput(cv2.dnn.blobFromImage(frame,1/255.,(640,640),swapRB=True))
        data=self.net.forward()
        if data.shape!=(1,84,8400):
            raise ValueError(f'Expected a COCO YOLOv8 [1,84,8400] export, received {data.shape}')
        rows=data[0].T
        labels=rows[:,4:].argmax(1)
        objects={0:[],32:[]}
        for category, threshold in self.thresholds.items():
            select=rows[(labels==category)&(rows[:,4+category]>threshold)]
            if not len(select):continue
            a=select[:,:2]-[left,top]
            b=select[:,2:4]*.5
            xy=np.clip((a-b)/[sw,sh],0.,1.)
            wh=np.clip((a+b)/[sw,sh],0.,1.)-xy
            valid=(wh>0).all(axis=1)
            boxes=np.column_stack([xy,wh])[valid]; scores=select[valid,4+category]
            if not len(boxes):continue
            keep=np.array(cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),threshold,.5)).ravel()
            objects[category]=[(boxes[i],float(scores[i])) for i in keep]
        return objects
