import numpy as np

FAR = .01
REG_PX, S_OK, SHIFT_OK, MIN_INL, S_MAX = 3., .02, 3., 30, .10

def register(edit,inp,Wc):
    """§3.6: SIFT (6000, Lowe .75, as lift91942.sift_similarity) on the pixels with W < .01 of both images, RANSAC similarity
    edit -> input (cv2.estimateAffinePartial2D, 3 px). shift = displacement of the image centre (lift91942.py convention).
    -> (record, registered edit)."""
    import cv2
    h,w=edit.shape[:2];far=((Wc<FAR)*255).astype(np.uint8)
    sift=cv2.SIFT_create(6000)
    ka,da=sift.detectAndCompute(cv2.cvtColor(edit,cv2.COLOR_RGB2GRAY),far);kb,db=sift.detectAndCompute(cv2.cvtColor(inp,cv2.COLOR_RGB2GRAY),far)
    r=dict(far_px=int((Wc<FAR).sum()),keypoints=[len(ka),len(kb)],matches=0,inliers=0,s=None,rotation_deg=None,shift_px=None,
           tx=None,ty=None,A=None,median_inlier_disp_px=None)
    A=None
    if da is not None and db is not None and len(ka)>=2 and len(kb)>=2:
        good=[p[0] for p in cv2.BFMatcher().knnMatch(da,db,k=2) if len(p)==2 and p[0].distance<.75*p[1].distance]
        r['matches']=len(good)
        if len(good)>=3:
            a=np.float32([ka[m.queryIdx].pt for m in good]);b=np.float32([kb[m.trainIdx].pt for m in good])
            A,inl=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=REG_PX)
            if A is not None:
                inl=inl.ravel().astype(bool);c=np.array([w/2,h/2])
                cen=np.matmul(A[:,:2],c)+A[:,2]-c
                r.update(inliers=int(inl.sum()),s=float(np.hypot(A[0,0],A[1,0])),rotation_deg=float(np.degrees(np.arctan2(A[1,0],A[0,0]))),
                         shift_px=float(np.hypot(*cen)),tx=float(A[0,2]),ty=float(A[1,2]),A=A.tolist(),
                         median_inlier_disp_px=float(np.median(np.linalg.norm(a[inl]-b[inl],axis=1))) if inl.any() else None)
    if A is not None and abs(r['s']-1)<=S_OK and r['shift_px']<=SHIFT_OK:r['decision']='accepted';out=edit
    elif A is not None and r['inliers']>=MIN_INL and abs(r['s']-1)<=S_MAX:
        r['decision']='warped';out=cv2.warpAffine(edit,A,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        r['out_of_frame_px']=int((cv2.warpAffine(np.ones((h,w),np.uint8),A,(w,h),flags=cv2.INTER_NEAREST,borderValue=0)==0).sum())
    else:r['decision']='misregistered';out=edit
    # v9.19.66 R3: a textureless far region (< 30 SIFT keypoints in either image) cannot be matched; if the far region is >= 5% of the
    # frame and the raw edit equals the input there (PSNR >= 40 dB), nothing moved: accept without warping.
    if r['decision']=='misregistered' and min(r['keypoints'])<30 and r['far_px']>=.05*h*w:
        fm=Wc<FAR;e_=np.mean((edit.astype('f8')[fm]-inp.astype('f8')[fm])**2);ps=float(10*np.log10(255**2/max(e_,1e-10)))
        r['far_psnr_textureless']=ps
        if ps>=40.:r['decision']='accepted (textureless far region, far PSNR %.1f dB)'%ps;out=edit
    return r,out
