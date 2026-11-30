"""Run optional bilateral MediaPipe candidates on source RGB around tracked body wrists."""
import argparse
import hashlib
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from hand_observations import save_packet


def detect_hand(detector, image, wrists, elbow, side, torso):
    direction = wrists[side]-elbow
    direction = direction / max(1,np.linalg.norm(direction))
    h,w = image.shape[:2]
    center = wrists[side] + .085*torso*direction
    for factor,turn in ((.80,0),(1.04,0),(.72,1),(.87,3)):
        radius = np.clip(factor*torso,64,min(w,h)) / 2
        x,y = np.maximum(np.rint(center-radius).astype(int),0)
        X,Y = np.minimum(np.rint(center+radius).astype(int),[w,h])
        if min(X-x,Y-y)<32:
            continue
        tile=cv2.resize(image[y:Y,x:X], (256,256), interpolation=cv2.INTER_LINEAR)
        rgb=np.ascontiguousarray(np.rot90(cv2.cvtColor(tile,cv2.COLOR_BGR2RGB),turn))
        out=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
        choices=[]
        for hand, labels in zip(out.hand_landmarks,out.handedness):
            uv=np.array([[p.x,p.y] for p in hand]);u,v=uv.T
            if turn==1:uv=np.column_stack([1-v,u])
            if turn==3:uv=np.column_stack([v,1-u])
            xy=uv*[X-x,Y-y]+[x,y]
            distance=np.linalg.norm(wrists-xy[0],axis=-1)
            if distance[side]>.28*torso or distance[1-side]-distance[side]<.035*torso:
                continue
            if not .065*torso < np.ptp(xy,axis=0).max() < .72*torso:
                continue
            choices.append((distance[side], xy, labels[0].score))
        if choices:
            _,xy,handedness_score=min(choices,key=lambda item:item[0])
            return xy,handedness_score
    return None,0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('video','wholebody','model','out'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int)
    args=parser.parse_args()
    sha=hashlib.sha256()
    with args.video.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            sha.update(chunk)
    source=sha.hexdigest()
    with np.load(args.wholebody,allow_pickle=False) as wb:
        points,scores,target=wb['keypoints'],wb['scores'],wb['target_valid']
        w,h,fps=int(wb['width']),int(wb['height']),float(wb['fps'])
        if source!=str(wb['source_sha256']):
            raise ValueError('WholeBody and RGB have different fingerprints')
    stop=len(points) if args.stop is None else args.stop
    if not 0<=args.start<stop<=len(points):
        raise ValueError('Invalid frame interval')
    frames=np.arange(args.start,stop)
    xy=np.full((len(frames),2,21,2),np.nan,np.float32)
    seen=np.zeros((len(frames),2),bool); chirality=np.zeros((len(frames),2),np.float32)
    options=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=2,min_hand_detection_confidence=.42,
        min_hand_presence_confidence=.5)
    cap=cv2.VideoCapture(str(args.video));cv2.setNumThreads(1)
    try:
        if (int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(points) or abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.02
                or (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))!=(w,h)):
            raise ValueError('Video and WholeBody timeline or size differ')
        cap.set(cv2.CAP_PROP_POS_FRAMES,args.start)
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            for j,i in enumerate(frames):
                ok,im=cap.read()
                if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=i+1:
                    raise RuntimeError(f'Could not read original frame {i}')
                if not target[i]:
                    continue
                body=points[i];wrists=body[9:11]
                torso=max(np.linalg.norm(body[5:7].mean(0)-body[11:13].mean(0)),np.linalg.norm(body[5]-body[6]))
                if not np.isfinite(torso) or torso<10 or not np.isfinite(wrists).all():
                    continue
                for side in (0,1):
                    if scores[i,9+side]<.25 or not np.isfinite(body[7+side]).all():
                        continue
                    hand,quality=detect_hand(detector,im,wrists,body[7+side],side,torso)
                    if hand is not None:
                        seen[j,side]=True;xy[j,side]=hand;chirality[j,side]=quality
                if (j+1)%300==0:
                    print(f'{j+1}/{len(frames)} frames',flush=True)
    finally:
        cap.release()
    save_packet(args.out,dict(frames=frames,mp_points=xy,mp_valid=seen,handedness_score=chirality,
            source_sha256=np.array(source),fps=np.float32(fps),width=np.int32(w),height=np.int32(h),
            mediapipe_version=np.array(mp.__version__)))
    print('MediaPipe raw candidates per side:',seen.sum(0).tolist(),flush=True)


if __name__=='__main__':
    main()
