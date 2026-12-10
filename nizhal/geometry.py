import json, warnings
import numpy as np

def load_calibration(path):
    with open(path) as f: return json.load(f)

def homography(image_pts, world_pts):
    a=[]
    for (x,y),(X,Y) in zip(image_pts,world_pts):
        a += [[x,y,1,0,0,0,-X*x,-X*y,-X],[0,0,0,x,y,1,-Y*x,-Y*y,-Y]]
    _,_,v=np.linalg.svd(np.asarray(a)); h=v[-1].reshape(3,3); return h/h[2,2]

def foot_points(boxes):
    b=np.asarray(boxes,float); return np.c_[(b[:,0]+b[:,2])/2,b[:,3]]

def pixels_to_world(points, calib=None, px_per_m=None):
    p=np.asarray(points,float)
    if calib:
        h=homography(calib['image_pts'],calib['world_pts']); q=np.c_[p,np.ones(len(p))]@h.T; return q[:,:2]/q[:,2,None]
    if px_per_m is None: raise ValueError('px_per_m is required without calibration')
    warnings.warn('No calibration: using one global pixel scale; perspective is ignored.', RuntimeWarning)
    return p/float(px_per_m)
