"""Camera-orientation normalization without changing output coordinates."""
import numpy as np


def rotate_frame(frame,degrees):
    if degrees not in (0,90,180,270): raise ValueError('rotation must be 0, 90, 180 or 270')
    if degrees==0: return frame
    return np.ascontiguousarray(np.rot90(frame,degrees//90))


def restore_boxes(boxes,width,height,degrees):
    a=np.asarray(boxes,float).reshape(-1,4)
    if not len(a): return a
    corners=np.stack([a[:,[0,1]],a[:,[0,3]],a[:,[2,1]],a[:,[2,3]]],axis=1)
    x,y=corners[:,:,0].copy(),corners[:,:,1].copy()
    if degrees==90: corners[:,:,0]=width-y; corners[:,:,1]=x
    elif degrees==180: corners[:,:,0]=width-x; corners[:,:,1]=height-y
    elif degrees==270: corners[:,:,0]=y; corners[:,:,1]=height-x
    elif degrees!=0: raise ValueError('invalid rotation')
    return np.c_[corners.min(1),corners.max(1)]
