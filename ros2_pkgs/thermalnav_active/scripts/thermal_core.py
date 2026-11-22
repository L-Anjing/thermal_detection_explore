"""Radiometric hot-region candidates; no model coordinates or semantic input."""
import cv2
import numpy as np


def detect_hot_regions(kelvin,threshold=300.15,min_area=18,min_height=6):
    valid=np.isfinite(kelvin)&(kelvin>0.)
    mask=(valid&(kelvin>=threshold)).astype(np.uint8)*255
    # Bridge tiny silhouette gaps (head/torso/limbs), without inventing heat.
    connected=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(connected,8)
    detections=[]
    for index in range(1,count):
        x,y,w,h,area=map(int,stats[index])
        if area<min_area or h<min_height or h/max(w,1)<.8:continue
        actual=(labels==index)&(mask>0)
        if np.count_nonzero(actual)<min_area:continue
        values=kelvin[actual];peak=float(np.percentile(values,95));mean=float(np.mean(values))
        # Evidence score, not a calibrated probability of human identity.
        score=float(np.clip(.5+.4*(peak-threshold)/10.,.5,.98))
        detections.append(dict(x=x,y=y,width=w,height=h,score=score,mean_kelvin=mean,peak_kelvin=peak,area=int(np.count_nonzero(actual))))
    return detections,mask


def thermal_color(kelvin,low=288.15,high=313.15):
    return cv2.applyColorMap(thermal_gray(kelvin,low,high),cv2.COLORMAP_INFERNO)


def thermal_gray(kelvin,low=289.15,high=311.15):
    """Fixed white-hot radiometric window; no RGB/semantics or framewise AGC."""
    if high<=low:raise ValueError('thermal display high must exceed low')
    normalized=np.nan_to_num((kelvin-low)/(high-low),nan=0.,posinf=1.,neginf=0.)
    return np.uint8(np.clip(normalized,0.,1.)*255)
