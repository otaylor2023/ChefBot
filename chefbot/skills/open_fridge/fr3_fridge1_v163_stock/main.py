"""Open an unseen refrigerator using RGB edge pairs, RGB-D geometry, and measured-motion arc following.

Runtime inputs are exclusively the public robot API. No scene IDs, simulator state,
run artifacts are loaded. The lab right-door recovery uses a demonstrated wrist viewing posture. Opening is estimated from wrist depth planes when available, with a hand-motion fallback;
no simulator angle is read. This no-LLM variant uses the
stated initial approach distance and away-from-hinge side as geometric priors.
"""
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

LAST_CAMERAS={}


def quat(R):
    q = Rotation.from_matrix(R).as_quat()
    return q[[3, 0, 1, 2]]


def observe(robot,names):
    """A bad camera frame need not discard the other camera's observation."""
    cameras={}
    for name in names:
        for retry in range(3):
            try:
                ob=robot.observe([name])
                for key,cam in ob['cameras'].items():
                    cam['_step']=ob['proprio']['step']
                    cameras[key]=cam
                    LAST_CAMERAS[key]=cam
                break
            except RuntimeError as exc:
                robot.log('camera_retry',name,retry,str(exc))
                if 'FatalError' in str(exc):continue
                p=robot.proprio();F=np.array(p['flange_pose_odom'])
                pos=F[:3,3]+np.array([-.012,0,.006])
                move(robot,pos,F[:3,:3],np.array(p['base_pose_odom']),.4,
                     1 if p['gripper_closed_cmd'] else 0)
        if name not in cameras and name in LAST_CAMERAS:
            cameras[name]=LAST_CAMERAS[name]
            robot.log('cached_camera',name,'capture_step',cameras[name]['_step'])
    return {'proprio':robot.proprio(),'cameras':cameras}


def move(robot, pos, R, base, seconds, grip=0, frm=None):
    """The flange to (pos, R) and the base to `base` over `seconds`, from where they are (or from `frm`, the last
    command (pos, R, base): a stream of short moves then continues smoothly instead of restarting at the hand)."""
    p = robot.proprio()
    F = np.array(p['flange_pose_odom'])
    b0 = np.array(p['base_pose_odom'])
    if frm is not None:
        F = np.eye(4); F[:3, 3], F[:3, :3] = frm[0], frm[1]; b0 = np.asarray(frm[2], dtype=float)
    turn = Slerp([0, 1], Rotation.from_matrix([F[:3, :3], R]))
    grip = 1.0 if p.get('gripper_closed_cmd') else 0.0  # the row's gripper column follows the last command: a 0 after a grasp would open the hand
    rows = []
    for t in np.linspace(0, 1, max(1, int(seconds*15))+1)[1:]:
        rows.append([*(F[:3, 3]*(1-t)+pos*t), *quat(turn(t).as_matrix()), grip,
                     *(b0*(1-t)+base*t)])
    out = robot.act(rows)
    robot.log('move', pos.tolist(), 'base', np.asarray(base).tolist(), 'last', out['steps'][-1])
    return out['proprio']


def cloud(cam):
    d = cam['depth']
    v,u = np.indices(d.shape)
    K=cam['K']; T=cam['cam_to_odom']
    pc=np.stack([(u-K[0,2])*d/K[0,0],(v-K[1,2])*d/K[1,1],d],-1)
    return pc @ T[:3,:3].T + T[:3,3]


def geometric_bar_boxes(robot,cam):
    """Pair vertical RGB edges and screen them with public metric depth samples."""
    gray=cv2.cvtColor(cam['rgb'],cv2.COLOR_RGB2GRAY)
    edges=cv2.Canny(gray,35,100)
    raw=cv2.HoughLinesP(edges,1,np.pi/360,35,minLineLength=50,maxLineGap=15)
    if raw is None:return []
    lines=[]
    xyz=cloud(cam);depth=cam["depth"]
    raw_vertical=0
    for x0,y0,x1,y1 in np.asarray(raw).reshape(-1,4):
        if y0>y1:x0,y0,x1,y1=x1,y1,x0,y0
        if y1-y0<55 or abs(x1-x0)>.25*(y1-y0):continue
        slope=(x1-x0)/(y1-y0)
        raw_vertical+=1
        yy=np.linspace(y0,y1,12).astype(int)
        xx=np.clip(np.round(x0+slope*(yy-y0)),0,639).astype(int)
        # Search a narrow band beside the edge because edge depth may be invalid.
        reachable=np.zeros(len(yy),bool)
        for shift in [-3,0,3]:
            uu=np.clip(xx+shift,0,639);pts=xyz[yy,uu]
            reachable|=(depth[yy,uu]>0)&(pts[:,0]>.4)&(pts[:,0]<1.1)&(abs(pts[:,1])<.45)&(pts[:,2]>.25)&(pts[:,2]<1.05)
        if np.sum(reachable)<3:continue
        lines.append((int(y0),int(y1),float(slope),float(x0-slope*y0)))
    robot.log("reachable_edge_lines",raw_vertical,len(lines))
    lines=sorted(lines,key=lambda l:-(l[1]-l[0]))[:120]
    xyz=cloud(cam);depth=cam['depth'];possible=[];sideface_rejections=0
    proposal_pairs=[]
    for i,a in enumerate(lines):
        proposal_pairs.extend((a,b,False) for b in lines[i+1:])
        # A bar may show one strong RGB boundary and a weak opposite boundary.
        # Test generic 20/40 mm cross-sections beside that observed edge.
        yy=np.linspace(a[0],a[1],12).astype(int)
        xx=np.clip(np.round(a[2]*yy+a[3]),0,639).astype(int)
        ds=[]
        for shift in [-3,0,3]:
            uu=np.clip(xx+shift,0,639);pp=xyz[yy,uu]
            good=(depth[yy,uu]>0)&(pp[:,0]>.4)&(pp[:,0]<1.1)&(abs(pp[:,1])<.45)&(pp[:,2]>.25)&(pp[:,2]<1.05)
            ds.extend(depth[yy,uu][good].tolist())
        if len(ds)<3:continue
        d=float(np.median(ds))
        for width_m in [.020,.040]:
            separation=width_m*cam['K'][0,0]/d
            for sign in [-1,1]:
                b=(a[0],a[1],a[2],a[3]+sign*separation)
                proposal_pairs.append((a,b,True))
    single_boxes=set();single_accepted=0
    for a,b,single_edge in proposal_pairs:

        ya=max(a[0],b[0]);yb=min(a[1],b[1])
        if yb-ya<55 or abs(a[2]-b[2])>.30:continue
        ym=(ya+yb)/2;xa=a[2]*ym+a[3];xb=b[2]*ym+b[3]
        if xa>xb:xa,xb=xb,xa
        if not 5<xb-xa<65:continue
        yy=np.linspace(ya+5,yb-5,16).astype(int)
        aa=a[2]*yy+a[3];bb=b[2]*yy+b[3]
        cc=np.clip(np.round((aa+bb)/2),0,639).astype(int)
        ll=np.clip(np.round(np.minimum(aa,bb)-10),0,639).astype(int)
        rr=np.clip(np.round(np.maximum(aa,bb)+10),0,639).astype(int)
        pts=xyz[yy,cc]
        good=(depth[yy,cc]>0)&(pts[:,0]>.4)&(pts[:,0]<1.1)&(abs(pts[:,1])<.45)&(pts[:,2]>.25)&(pts[:,2]<1.05)
        if np.sum(good)<5:continue
        pp=pts[good]
        if np.ptp(pp[:,2])<.05:continue
        near=good&(abs(pts[:,2]-.65)<.13)
        if np.sum(near)<3:near=good
        left=np.where(depth[yy,ll]>0,xyz[yy,ll,0],np.nan)
        right=np.where(depth[yy,rr]>0,xyz[yy,rr,0],np.nan)
        both=near&(depth[yy,ll]>0)&(depth[yy,rr]>0)
        if np.sum(both)>=3:
            across_x=float(np.median(abs(xyz[yy,ll,0][both]-xyz[yy,rr,0][both])))
            across_y=float(np.median(abs(xyz[yy,ll,1][both]-xyz[yy,rr,1][both])))
            # A front-facing panel changes mainly laterally across its bar.
            # Tolerate substantial yaw and 15 mm of depth mixing/noise.
            if across_x>2*across_y+.015:
                sideface_rejections+=1
                continue
        background=np.fmax(left,right)
        valid=near&np.isfinite(background)
        if np.sum(valid)<3:continue
        protrusion=float(np.median(background[valid]-pts[valid,0]))
        if protrusion<.015:continue
        h=pp[np.argmin(abs(pp[:,2]-.65))]
        quality=8*np.clip(protrusion,0,.10)-1.5*abs(np.linalg.norm(h[:2])-.65)-.2*abs(h[2]-.65)+.1*min((yb-ya)/200,1)
        xs=[a[2]*ya+a[3],a[2]*yb+a[3],b[2]*ya+b[3],b[2]*yb+b[3]]
        box=[max(0,int(min(xs))-3),ya,min(639,int(max(xs))+3),yb]
        possible.append((float(quality),box,protrusion))
        if single_edge:
            single_boxes.add(tuple(box));single_accepted+=1
    kept=[]
    for quality,box,protrusion in sorted(possible,reverse=True):
        x0,y0,x1,y1=box;area=(x1-x0)*(y1-y0)
        duplicate=False
        for d in kept:
            a,b,c,e=d['box'];inter=max(0,min(x1,c)-max(x0,a))*max(0,min(y1,e)-max(y0,b))
            if inter/max(1,area+(c-a)*(e-b)-inter)>.55:duplicate=True;break
        if duplicate:continue
        kept.append({'box':box,'score':.30,'label':'geometric vertical handle','proposal_quality':quality,'proposal_protrusion':protrusion,'has_single_edge_support':tuple(box) in single_boxes})
        if len(kept)>=40:break
    image=cam['rgb'].copy()
    for j,d in enumerate(kept[:12]):
        x0,y0,x1,y1=d['box'];cv2.rectangle(image,(x0,y0),(x1,y1),(0,230,255),1)
        cv2.putText(image,str(j),(x0,max(14,y0)),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
    robot.save_image('geometric_bar_proposals',image)
    robot.log('geometric_proposal_count',len(lines),len(possible),len(kept))
    robot.log('proposal_sideface_rejections',sideface_rejections)
    robot.log('single_edge_proposals',sum(p[2] for p in proposal_pairs),single_accepted,sum(d['has_single_edge_support'] for d in kept))
    return kept


def dino_handle(robot, cam):
    """The asked-for door's handle in the pole view by Grounding DINO (2026-11-18: the edge search took the shiny
    doors' vertical reflections for handles). Tall narrow boxes only (the freezer's handle is horizontal), each placed in
    3-D from the depth in its middle strip; the left door's handle is the one farthest to the robot's left (y), the right
    door's the farthest right. The point: the bar's front (the nearer 30% of its depth), at GRASP_Z_M if the box spans
    it. None: no handle found (the edge search is used)."""
    try:
        dets = robot.detect(cam['rgb'], ['vertical refrigerator door handle', 'door handle'], model='grounding-dino', threshold=.2)
    except Exception as exc:  # noqa: BLE001  (no vision server: the edge search)
        robot.log('dino_handle', 'detect failed', str(exc)[:160]); return None
    xyz = cloud(cam); depth = cam['depth']; found = []
    for det in dets:
        x0, y0, x1, y1 = [int(round(v)) for v in det['box']]
        x0, x1 = max(0, x0), min(depth.shape[1] - 1, x1); y0, y1 = max(0, y0), min(depth.shape[0] - 1, y1)
        w, ht = x1 - x0, y1 - y0
        if w < 4 or ht < 50 or ht < 1.8 * w: continue
        mid = (x0 + x1) // 2; half = max(2, int(.25 * w))
        near = depth[y0:y1, x0:x1]; dz = float(np.median(near[near > 0])) if np.any(near > 0) else 0.
        pair = dz > 0 and w * dz / cam['K'][0, 0] > .04  # wider than one handle: both handles in one box (2026-11-18)
        if pair:  # aim at the asked-for door's side of the box (image left is the robot's left)
            mid = x0 + w // 4 if DOOR == 'left' else x1 - w // 4; half = max(2, w // 10)
        strip = np.zeros(depth.shape, bool); strip[y0 + 3:y1 - 2, mid - half:mid + half + 1] = True
        strip &= (depth > 0) & (xyz[:, :, 0] > .3) & (xyz[:, :, 0] < 1.1) & (abs(xyz[:, :, 1]) < .45)
        pts = xyz[strip]
        if len(pts) < 20: continue
        lo, hi = np.percentile(pts[:, 2], [5, 95])
        # the bar's front: its nearest points (a box around both handles takes in the seam, through which the depth is
        # deep inside the fridge: the nearer 30% put the handle 3-5 cm too deep and the fingers closed short, 2026-11-18)
        front = np.percentile(pts[:, 0], 10); pts = pts[pts[:, 0] < front + .03]
        h = np.median(pts, axis=0); h[0] = front; h[2] = float(np.clip(GRASP_Z_M, lo + .03, hi - .03))
        found.append({'box': [x0, y0, x1, y1], 'score': float(det['score']), 'label': det.get('label'), 'h': h.tolist(), 'pair': bool(pair),
                      'zrange': [float(lo), float(hi)]})
    img = cam['rgb'].copy()
    for f in found:
        cv2.rectangle(img, tuple(f['box'][:2]), tuple(f['box'][2:]), (0, 255, 0), 2)
    robot.save_image('dino_handles', img)
    robot.log('dino_handle', 'detections', len(dets), 'tall', [[round(v, 3) for v in f['h']] + [round(f['score'], 2)] for f in found])
    if not found: return None
    # duplicates of one handle (two queries): merge boxes within 1.5 cm sideways, keeping the higher score
    merged = []
    for f in sorted(found, key=lambda f: -f['score']):
        if all(abs(f['h'][1] - g['h'][1]) > .015 for g in merged): merged.append(f)
    pick = max(merged, key=lambda f: f['h'][1]) if DOOR == 'left' else min(merged, key=lambda f: f['h'][1])
    robot.log('dino_handle', DOOR, 'handles_y', sorted(round(f['h'][1], 3) for f in merged), 'chosen', [round(v, 3) for v in pick['h']])
    return dict(pick, n_handles=len(merged))


def locate(robot, cam):
    """Detect vertical bars, reject robot depth, and use the stated approach-side prior."""
    views=cam if isinstance(cam,list) else [cam]
    candidates=[]
    for vi,cam in enumerate(views):
        xyz=cloud(cam)
        for model in ['geometry']:
            dets=geometric_bar_boxes(robot,cam)
            for det in dets:
                if 'handle' not in det['label']:continue
                box=np.array(det['box'],float)
                x0,y0,x1,y1=np.clip(np.round(box),[0,0,0,0],[639,479,639,479]).astype(int)
                w=x1-x0;ht=y1-y0
                if w<5 or w>90 or ht<55 or ht<1.5*w:continue
                mid=(x0+x1)//2;half=max(2,int(w*.2))
                mask=np.zeros(cam['depth'].shape,bool)
                mask[y0+5:y1-4,max(x0,mid-half):min(x1+1,mid+half+1)]=True
                mask &= (cam['depth']>0)&(xyz[:,:,0]>.4)&(xyz[:,:,0]<1.1)&(abs(xyz[:,:,1])<.45)&(xyz[:,:,2]>.25)&(xyz[:,:,2]<1.05)
                pts=xyz[mask]
                if len(pts)<20:continue
                lo,hi=np.percentile(pts[:,2],[5,95])
                if hi-lo<.05:continue
                z=float(np.clip(.65,lo+.015,hi-.015))
                near=mask&(abs(xyz[:,:,2]-z)<.025)
                pts=xyz[near]
                if len(pts)<8:continue
                h=np.median(pts,axis=0);h[0]=np.percentile(pts[:,0],30)
                depth=float(np.median(cam['depth'][near]))
                width_m=w*depth/cam['K'][0,0]
                if width_m>.090:continue
                border=(cam['depth']>0)&(abs(xyz[:,:,2]-h[2])<.08)&(abs(xyz[:,:,1]-h[1])<.12)&(abs(xyz[:,:,0]-h[0])<.15)
                border[max(0,y0):y1+1,max(0,x0-5):min(640,x1+6)]=False
                protrusion=float(np.median(xyz[:,:,0][border])-h[0]) if np.sum(border)>30 else 0.
                score=float(det['score'])*1+5*np.clip(protrusion,0,.07)-1.0*abs(h[2]-.65)-1.5*abs(np.linalg.norm(h[:2])-.65)
                record={'view':vi,'model':model,'box':[int(x0),int(y0),int(x1),int(y1)],'h':h.tolist(),'score':float(score),'width_m':float(width_m),'protrusion':protrusion,'zrange':[float(lo),float(hi)],'has_single_edge_support':bool(det.get('has_single_edge_support',False))}
                robot.log('bar_candidate',record)
                candidates.append(record)
    dino=dino_handle(robot,views[0]) if DOOR in ('left','right') else None
    if not candidates:
        if dino is None or dino['n_handles'] < 2:
            raise ValueError('No geometric bars or distinct depth-localized handle pair')
        candidates.append(dict(dino, view=0))
    # Merge repeated detections of the same physical bar across models and views.
    groups=[]
    for c in sorted(candidates,key=lambda c:-c['score']):
        h=np.array(c['h'])
        matched=next((g for g in groups if np.linalg.norm(h[:2]-np.array(g['h'])[:2])<.025),None)
        if matched is None:groups.append(dict(c,support_views=[c['view']]))
        elif c['view'] not in matched['support_views']:
            matched['score']+=.015
            matched['support_views'].append(c['view'])
    # Two neighboring bars at the same front depth support a door-handle pair.
    # A dispenser border or isolated cabinet edge lacks this evidence.
    for c in groups:
        partners=[d for d in groups if d is not c and abs(d['h'][0]-c['h'][0])<.03
                  and .04<abs(d['h'][1]-c['h'][1])<.25 and abs(d['h'][2]-c['h'][2])<.25]
        if partners:
            c['score']+=.10
            robot.log('coplanar_bar_pair_support',c['h'],len(partners))
    selected=max(groups,key=lambda c:c['score'])
    h=np.array(selected['h'])
    # The brief places the base away from the scored door's hinge. For neighboring
    # paired bars, its handle is the outer bar farther from the initial base line.
    paired=[c for c in groups if abs(c['h'][0]-h[0])<.08 and .025<abs(c['h'][1]-h[1])<.25
            and abs(c['h'][2]-h[2])<.25 and c['score']>.45*selected['score']]
    central=[c for c in candidates if abs(c['h'][1])<CENTRAL_Y_M]
    # (a lone box: one handle found, whether or not its box is wide enough to count as both: 2026-12-07 134037 and
    # 134206, a 3.3 cm box on the right door's handle passed as "both handles" and the aim went to it)
    if dino is not None and dino.get('n_handles',1)<2 and central:
        # one handle found (not both): "the leftmost" of one is whichever it found, and 3 of 5 runs 2026-12-07 it was the
        # other door's (the aim 1.5 cm toward the seam, 2.5 cm short: the fingers closed in front of the bar). Off the
        # pole bars' median by more than DINO_LONE_MAX_M: not trusted, the median aims (as in the 2 runs that caged)
        med=float(np.median([c['h'][1] for c in central]))
        if abs(dino['h'][1]-med)>DINO_LONE_MAX_M:
            robot.log('dino_handle','lone handle off the bars median: not used','dino_y',round(dino['h'][1],3),'median_y',round(med,3))
            dino=None
    if dino is not None:
        selected=dict(selected,view=0,box=dino['box'],h=dino['h'],source='grounding-dino')
        h=np.array(selected['h'])
        robot.log('door_asked',DOOR,'dino',np.round(h,3).tolist())
    elif DOOR in ('left','right') and central:
        # The door asked for: the pole camera only aims at the handles, the wrist camera picks the door's handle
        # (door_bar). The pole camera's bars on this shiny fridge are unreliable (2026-11-18: its best was the fridge's
        # side edge in one run, a stray edge 6 cm off the handles in another), but the robot is parked facing the
        # handles, so: the median of the bars within CENTRAL_Y_M of its centreline, at GRASP_Z_M, where the handles
        # stand out of the doors (lower down they are nearly flush). The wrist view from there sees both handles.
        hh=np.median(np.array([c['h'] for c in central]),axis=0);hh[2]=GRASP_Z_M
        selected=dict(min(central,key=lambda c:abs(c['h'][1]-hh[1])));selected['h']=hh.tolist()
        h=np.array(selected['h'])
        robot.log('door_asked',DOOR,'central_y',np.round(np.sort([c['h'][1] for c in central]),3).tolist(),'aim',np.round(h,3).tolist())
    elif paired:
        selected=max([selected]+paired,key=lambda c:abs(c['h'][1]))
        h=np.array(selected['h'])
        robot.log('paired_bar_approach_prior',selected)
    if DOOR == "right":
        h[2] = GRASP_Z_M  # The upper part of the bar stands clear of the door.
    cam=views[selected['view']];xyz=cloud(cam)
    x0,y0,x1,y1=selected['box']
    mask=(cam['depth']>0)&(abs(xyz[:,:,2]-h[2])<.22)&(abs(xyz[:,:,1]-h[1])<.35)&(abs(xyz[:,:,0]-h[0])<.16)
    mask[max(0,y0-5):y1+6,max(0,x0-8):x1+9]=False
    pts=xyz[mask][::4]
    n=np.array([1.,0.,0.])
    if len(pts)>40:
        best=None
        for a in np.linspace(-.25,.25,101):
            nn=np.array([np.cos(a),np.sin(a),0.])
            dd=pts@nn;err=np.median(abs(dd-np.median(dd)))
            if best is None or err<best[0]:best=(err,nn)
        n=best[1]
    lateral=np.array([-n[1],n[0],0.])
    side=1 if np.dot(h,lateral)>0 else -1
    if DOOR=='left':side=1     # hinged on its left: the hinge farther along +lateral (the robot's left)
    elif DOOR=='right':side=-1
    radius=.50
    robot.log('selected_bar',selected)
    robot.log('geometry',{'handle':h.tolist(),'normal':n.tolist(),'hinge_side':side,'radius':radius,'source':'detectors_and_stated_approach_prior'})
    return h,n,lateral,side,radius


def door_bar(robot,h,n,lat,front,side,region,door):
    """The asked-for door's handle in the wrist view, by bars standing out of the door: in side-to-side bins of 2 mm,
    those holding points 2 cm or more in front of the door surface; consecutive ones are one bar, a gap (the doors'
    seam, where depth is the door's or missing) splits bars. A French pair's two handles, ~2.5 cm apart, come out as two
    runs; the left door's handle is the run farthest to the robot's left (lat), the right door's the farthest right.
    None: no bar seen. (2026-11-18: seen together the two handles and the seam merged into one ~7 cm shape and the
    hand stayed on the seam; a side cut then let the hand slip onto the other handle.)"""
    out=region&(front<door-.02)
    if np.sum(out)<40:
        robot.log('door_bar','nothing stands out of the door','door_offset',door);return None
    bins=np.arange(-.10,.1001,.002)
    counts,_=np.histogram(side[out],bins=bins)
    on=counts>=max(8,.15*counts.max())
    runs=[];i=0
    while i<len(on):
        if on[i]:
            j=i
            while j+1<len(on) and on[j+1]:j+=1
            lo,hi=bins[i],bins[j+1]
            if hi-lo>.032 and j-i>=6:
                # too wide for one handle (~2-2.5 cm): two side by side with a seam too thin to show; split at the
                # emptiest bin in the run's middle half
                a=i+(j-i)//4;b=j-(j-i)//4
                k=a+int(np.argmin(counts[a:b+1]))
                for l2,h2 in ((bins[i],bins[k]),(bins[k+1],bins[j+1])):
                    if MIN_BAR_M<=h2-l2<=.055:runs.append((l2,h2))
            elif MIN_BAR_M<=hi-lo<=.055:runs.append((lo,hi))
            i=j+1
        else:i+=1
    if not runs:
        raw=[];i=0
        while i<len(on):
            if on[i]:
                j=i
                while j+1<len(on) and on[j+1]:j+=1
                raw.append([round(float(bins[i]),3),round(float(bins[j+1]),3)]);i=j+1
            else:i+=1
        robot.log('door_bar','no bar-sized run','raw_runs_m',raw,'points',int(np.sum(out)),'door_offset',door);return None
    lo,hi=max(runs,key=lambda r:r[0]+r[1]) if DOOR=='left' else min(runs,key=lambda r:r[0]+r[1])
    pts=out&(side>=lo)&(side<=hi)
    xx=float(np.percentile(front[pts],30))
    # Where the hand goes, sideways: with its near finger in the seam beside the asked-for door's handle (2026-11-18:
    # the Franka Hand's fingers close together, and one sweeping across the pair's other handle stops both, so the bar
    # is caged only if that finger closes from the seam). The seam: the gap between this handle and its neighbour, if
    # seen; else SEAM_GAP_M past the handle's edge. The finger's middle in it: the hand's centre OPEN_HALF_M + half the
    # finger's thickness beyond. (lat points to the robot's left: the left door's handle is the leftmost run.)
    sgn=1. if DOOR=='left' else -1.
    edge=lo if DOOR=='left' else hi                       # the handle's edge toward the seam
    nb=[r for r in runs if (r[1]<=lo if DOOR=='left' else r[0]>=hi)]
    if nb:
        other=max(nb,key=lambda r:r[1]) if DOOR=='left' else min(nb,key=lambda r:r[0])
        seam=(edge+(other[1] if DOOR=='left' else other[0]))/2;gap=abs(edge-(other[1] if DOOR=='left' else other[0]))
    else:
        seam=edge-sgn*SEAM_GAP_M;gap=None
    yy=float(seam+sgn*(OPEN_HALF_M+FINGER_T_M/2))
    if abs(xx)>REFINE_MAX_M:
        robot.log('door_bar','rejected: moves the bar',round(xx,3),'along the approach');xx=0.
    hh=h+xx*n+yy*lat
    robot.log('door_bar',DOOR,'runs_m',[[round(a,3),round(b,3)] for a,b in runs],'chosen',[round(lo,3),round(hi,3)],
              'seam_m',round(float(seam),4),'seam_gap_m',None if gap is None else round(float(gap),4),'hand_at_m',round(yy,4),
              'delta',(hh-h).tolist(),'door_offset',door)
    return hh


def refine(robot,cam,h,n):
    """Find a protruding vertical bar in a metric neighborhood of the coarse grasp."""
    xyz=cloud(cam);lat=np.array([-n[1],n[0],0.])
    delta=xyz-h;front=delta@n;side=delta@lat
    region=(cam['depth']>0)&(abs(front)<.18)&(abs(side)<.10)&(abs(delta[:,:,2])<.09)
    # The hand's own fingertips are in this view: a bar's mask touching them merged into one component and moved the
    # bar 15 cm onto the fingers (2026-11-18). Keep only what lies beyond the fingertips along the approach, from the
    # hand's pose (a fixed camera depth cut also cut the handles when the coarse point was the door behind them).
    F=np.array(robot.proprio()['flange_pose_odom'])
    tip_front=float(np.dot(F[:3,3]+TIP_M*F[:3,2]-h,n))
    region&=front>tip_front+.012
    values=front[region]
    if len(values)<100:return h
    # The broad door surface is the dominant depth mode; a handle is in front of it.
    hist,edges=np.histogram(values,bins=np.arange(-.18,.185,.005))
    door=float((edges[np.argmax(hist)]+edges[np.argmax(hist)+1])/2)
    if DOOR in ('left','right'):
        hh=door_bar(robot,h,n,lat,front,side,region,door)
        # no handle seen: keep the aim (v163's refinement here moved the hand 5 cm onto the wrong place, 2026-11-18)
        return hh if hh is not None else h
    def components_at(panel):
        mask=(region&(front<panel-.025)).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        count,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
        candidates=[]
        for label in range(1,count):
            good=(labels==label)&region&(front<panel-.02)
            pts=delta[good]
            if len(pts)<35:continue
            span=np.percentile(pts[:,2],90)-np.percentile(pts[:,2],10)
            if span<.035:continue
            yy=float(np.median(side[good]));xx=float(np.percentile(front[good],30))
            width=float(np.percentile(side[good],90)-np.percentile(side[good],10))
            if width>.065:continue
            if abs(xx)>REFINE_MAX_M:continue  # a correction, not a different object: the pole camera's estimate is good to cm
            score=abs(yy)+.15*abs(xx)+.02*max(0,.08-span)
            candidates.append((score,xx,yy,label))
        return candidates,mask
    candidates,mask=components_at(door)
    if not candidates:
        peaks=[i for i in range(1,len(hist)-1) if hist[i]>=max(25,.10*np.max(hist))
               and hist[i]>=hist[i-1] and hist[i]>=hist[i+1]
               and (edges[i]+edges[i+1])/2>door+.030]
        tested=[door]
        for i in sorted(peaks,key=lambda i:-hist[i]):
            alternate=float((edges[i]+edges[i+1])/2)
            if min(abs(alternate-d) for d in tested)<.020:continue
            tested.append(alternate)
            candidates,mask=components_at(alternate)
            robot.log('alternate_depth_layer',alternate,'support',int(hist[i]),'components',len(candidates))
            if candidates:
                door=alternate
                break
            if len(tested)>=4:break
    robot.save_image('bar_depth_mask',np.repeat((mask*255)[:,:,None],3,axis=2))
    if not candidates:
        robot.log('geometric_refine_no_bar','door_offset',door)
        return h
    _,xx,yy,label=min(candidates)
    hh=h+xx*n+yy*lat
    robot.log('geometric_refine',hh.tolist(),'delta',(hh-h).tolist(),'door_offset',door,'components',len(candidates))
    return hh


def bar_in_hand(robot):
    """Is a bar inside the closed hand? The wrist camera's points between CAGE_NEAR_M from the flange and just short of
    the fingertips along the approach, within 2.5 cm of the hand's centre line sideways, and 2.5-10 cm above or below it
    (clear of the finger plates; a vertical handle runs on there). (caged, detail). No fresh wrist frame: (True, ...),
    as the fingers closed fully on what the wrist view had centred them on."""
    p=robot.proprio();F=np.array(p['flange_pose_odom'])
    obs=observe(robot,['wrist']);cam=obs['cameras'].get('wrist')
    if cam is None or cam.get('_step',-1)<p['step']:
        return True,'no fresh wrist frame: taken as caged'
    robot.save_image('cage_check_wrist',cam['rgb'])
    xyz=cloud(cam);valid=cam['depth']>0
    o=F[:3,3];az=F[:3,2]/np.linalg.norm(F[:3,2]);up=np.array([0.,0.,1.])
    lat=np.cross(az,up);lat/=max(np.linalg.norm(lat),1e-6)
    d=xyz-o;along=d@az;vert=d@up;side=d@lat
    zone=valid&(along>CAGE_NEAR_M)&(along<TIP_M-.005)&(abs(side)<.025)&(abs(vert)>.025)&(abs(vert)<.10)
    beyond=valid&(along>=TIP_M-.005)&(along<TIP_M+.15)&(abs(side)<.025)&(abs(vert)>.025)&(abs(vert)<.10)
    n_in,n_out=int(np.sum(zone)),int(np.sum(beyond))
    deep=float(np.percentile(along[zone],5)) if n_in>=CAGE_MIN_POINTS else None
    # the bars across the hand: runs of points in 2 mm bins along the hand's left (a gap between them is the doors'
    # seam). left: the robot's left as the hand faces the door (up x approach)
    leftv=np.cross(up,az);leftv/=max(np.linalg.norm(leftv),1e-6);wide=valid&(along>CAGE_NEAR_M)&(along<TIP_M-.005)&(abs(vert)>.025)&(abs(vert)<.10)
    lv=d@leftv;bins=np.arange(-.045,.0451,.002);counts,_=np.histogram(lv[wide&(abs(lv)<.045)],bins=bins)
    on=counts>=max(15,.15*(counts.max() if counts.size else 0));bars=[];i=0
    while i<len(on):
        if on[i]:
            j=i
            while j+1<len(on) and on[j+1]:j+=1
            if bins[j+1]-bins[i]>=.010:bars.append([round(float(bins[i]),3),round(float(bins[j+1]),3)])
            i=j+1
        else:i+=1
    # a bar in the hand: points enough AND a bar-wide run of them across it (2026-12-07: 500-3000 stray points, no
    # bar, passed the old 60-point rule twice and the fingers closed on nothing; a handle in the hand gave 27-59 k)
    return n_in>=CAGE_MIN_POINTS and len(bars)>=1,{'points_in_hand':n_in,'points_beyond':n_out,'bar_along_m':None if deep is None else round(deep,3),'bars_left_m':bars,
                                  'nearest_along_m':round(float(np.min(along[zone|beyond])),3) if np.any(zone|beyond) else None}


def wait_closed(robot,target,R,base):
    """Hold the hand on target until the fingers stop moving (the width steady to 0.5 mm twice, at most ~2.5 s): the
    real hand is still closing a second after the grasp is sent, and its status isn't reported, so v163's check one
    second in saw a width over 6 mm, then the pull saw ~0 and took the grip for lost (2026-11-18)."""
    p=move(robot,target,R,base,.5,0);last=p['gripper_width_m'];steady=0
    for k in range(12):
        p=move(robot,target,R,base,.25,0);w=p['gripper_width_m']
        # steady only counts once they've closed: fingers that haven't started moving are steady too (2026-11-18 17:37:
        # the cage was checked on the still-open hand, 7.85 cm, and the fingers closed late, outside the handle)
        steady=steady+1 if (abs(w-last)<.0005 and w<CLOSED_BELOW_M) else 0
        last=w
        if steady>=2:break
    robot.log('gripper_settled','width',round(float(p['gripper_width_m']),4),'checks',k+1)
    return p


def seat(robot,h,n,lateral,R,base):
    target=h-(.129-INSERT_M)*n  # the pads' middle INSERT_M past the bar's front face (v163: 0.012)
    # Correct lateral alignment while clear of the handle, then insert.
    p=move(robot,target-.10*n,R,base,1.5)
    if DOOR in ('left','right'):
        # a second, closer look before going in (the finger has to land in a seam ~1 cm wide): the wrist view's seam
        # again from 10 cm out, the aim corrected sideways (at most CLOSE_LOOK_MAX_M)
        for k in range(3):
            obs=observe(robot,['wrist']);cam=obs['cameras'].get('wrist')
            if cam is not None and cam['_step']>=p['step']:break
            p=move(robot,target-.10*n,R,base,.3)
        if cam is not None and cam['_step']>=p['step']:
            robot.save_image('close_look_wrist',cam['rgb'])
            h2=refine(robot,cam,h,n)
            dl=float(np.dot(h2-h,lateral))
            if abs(dl)<=CLOSE_LOOK_MAX_M:
                target=target+dl*lateral
                robot.log('close_look','aim corrected sideways by',round(dl,4))
                p=move(robot,target-.10*n,R,base,.6)
            else:robot.log('close_look','correction too large, ignored',round(dl,4))
        else:robot.log('close_look','no fresh wrist frame')
    p=move(robot,target,R,base,2.5)
    # Blocked? try beside it. With a door asked for, only millimetres: a French pair's other handle is ~2.5 cm away and
    # v163's 15/30 mm steps walked onto it (2026-11-18); the wrist view has already centred the hand on the bar.
    candidates=[0.,-.006,.006] if DOOR in ('left','right') else [0.,-.015,.015,-.030,.030]
    best=(float('inf'),target.copy())
    for j,shift in enumerate(candidates):
        candidate=target+shift*lateral
        if j:
            F=np.array(p['flange_pose_odom'])
            move(robot,F[:3,3]-.05*n,R,base,.7)
            move(robot,candidate-.07*n,R,base,.7)
            p=move(robot,candidate,R,base,1.4)
        p=move(robot,candidate,R,base,.6)
        F=np.array(p['flange_pose_odom'])
        error=float(np.dot(candidate-F[:3,3],n))
        robot.log('seat_candidate',shift,'normal_error',error)
        if error<best[0]:best=(error,candidate.copy())
        if error<.012:break  # (whether the bar blocks this approach: otherwise try beside it)
        if DOOR in ('left','right'):
            # Blocked: on the lab fridge that's the handle already in the hand, against its inside (2026-11-18: three
            # pushes, all ~18 mm short, then a settle that could never arrive). The wrist camera says whether it is:
            # then close here instead of pushing on.
            inside,detail=bar_in_hand(robot)
            robot.log('in_hand_check',shift,inside,detail)
            bars=detail.get('bars_left_m') or []
            if inside and len(bars)>=2 and j==0:
                # both handles of the pair inside the open hand: closing would trap both doors (their hinges are on
                # opposite sides: neither opens). The open fingers are OPEN_HALF_M each side of the hand's centre and
                # the pair with its seam spans ~6 cm, so centred on one handle the far finger still passes the other.
                # Put the far finger in the seam instead: the hand's centre OPEN_HALF_M to the asked-for door's side
                # of the seam (2026-11-18: the fingers kept stopping ~6 cm apart around both handles)
                bs=sorted(bars,key=lambda b:b[0])
                k_=min(range(len(bs)-1),key=lambda i:abs((bs[i][1]+bs[i+1][0])/2))  # the gap nearest the hand's centre
                seam=(bs[k_][1]+bs[k_+1][0])/2
                pick=bs[k_+1] if DOOR=='left' else bs[k_]
                off=seam+(OPEN_HALF_M if DOOR=='left' else -OPEN_HALF_M)
                F=np.array(p['flange_pose_odom']);up=np.array([0.,0.,1.]);az=F[:3,2]/np.linalg.norm(F[:3,2])
                leftv=np.cross(up,az);leftv/=np.linalg.norm(leftv)
                robot.log('two_bars_in_hand',bars,'seam_m',round(seam,3),'keeping',pick,'the far finger into the seam: shift_m',round(off,3))
                # out past the fingertips first, then across, then in, slowly: backed out only 4 cm (the bars ~7.5 cm
                # deep in the fingers) the fingers were still round the handles and the 6.4 cm move across slammed into
                # them, the hand never got there (2026-11-18 17:34, "it throws the gripper at the handle")
                back=F[:3,3]-SHIFT_BACK_M*az
                move(robot,back,R,base,1.2)
                move(robot,back+off*leftv,R,base,1.6)
                target=target+off*leftv
                global AIM_CORRECTION
                AIM_CORRECTION=AIM_CORRECTION+off*leftv  # and the next try starts from this aim
                p=move(robot,target,R,base,2.2)
                F=np.array(p['flange_pose_odom']);error=float(np.dot(target-F[:3,3],n))
                robot.log('seat_after_shift','normal_error',error)
                inside,detail=bar_in_hand(robot)
                robot.log('in_hand_check','after the shift',inside,detail)
                if len(detail.get('bars_left_m') or [])>=2:
                    robot.log('two_bars_in_hand','still: giving up rather than trapping both doors')
                    robot.gripper_move(.08,.1);move(robot,F[:3,3]-.08*az,R,base,1.0)
                    return p
            if inside and len(detail.get('bars_left_m') or [])<2:
                F=np.array(p['flange_pose_odom'])
                robot.log('in_hand','the bar is inside the open hand: closing here','short_by_m',error)
                p=move(robot,F[:3,3],R,base,.3)  # hold where it stopped: pushing on only presses the handle
                robot.gripper_grasp(GRASP_FORCE_N,.1)
                p=wait_closed(robot,F[:3,3],R,base)
                return grasp_outcome(robot,p,F[:3,3],R,base,n)
    target=best[1]
    p=move(robot,target,R,base,.7)
    # Settle onto the target before closing (v163 closed at once, up to 12 mm short): hold it until the hand is
    # within ARRIVE_M along the approach, at most 2 s more.
    for k in range(4):
        F=np.array(p['flange_pose_odom']);short=float(np.dot(target-F[:3,3],n))
        robot.log('settle',k,'short_by_m',short)
        if short<ARRIVE_M:break
        p=move(robot,target,R,base,.5)
    robot.gripper_grasp(GRASP_FORCE_N,.1)
    p=wait_closed(robot,target,R,base)
    return grasp_outcome(robot,p,target,R,base,n)


def cage_outcome(robot,p,n,R,base,tries=2):
    """With a door asked for the handle must end up caged: behind the pads, inside the hand (2026-11-18: a squeeze on the
    pads doesn't have the force to open the lab fridge). After the fingers settle, the wrist camera says where the bar
    is: nearer than the pads (bar_along_m < CAGED_ALONG_M) is caged, whatever the fingers' width (they stop at ~6 cm on
    the lab fridge, against its other handle or the door: the width says nothing); at the pads' depth it's between them:
    open, push CAGE_PUSH_M deeper, close again (at most `tries` times); not in the hand: empty."""
    global CAGED
    for k in range(tries+1):
        inside,detail=bar_in_hand(robot)
        robot.log('cage_check',inside,detail,'width',round(float(p['gripper_width_m']),4))
        if not inside:
            robot.log('empty_grasp','no bar inside the hand');return p
        if len(detail.get('bars_left_m') or [])>=2:
            robot.log('not_caged','both handles in the hand: pulling would hold both doors');return p
        if float(p['gripper_width_m'])>=CLOSED_BELOW_M:
            # the fingers never closed (still open wide): a bar deep in an open hand isn't caged (2026-11-18 17:37: caged
            # at 7.85 cm, the gripper hadn't moved, and the pull started on nothing)
            robot.log('not_caged','the fingers did not close','width',round(float(p['gripper_width_m']),4));return p
        # caged: the bar nearer than the pads AND the fingers closed past it (2026-12-07: stopped on the bar they read
        # 3.73 cm every time, closed behind it 1.4-1.5 cm; in run 134511 the camera put a pinched bar at 0.111 m, under
        # CAGED_ALONG_M, and a 3.73 cm pinch passed as caged: the pull would have pulled on the pads)
        past=float(p['gripper_width_m'])<CAGED_WIDTH_MAX_M
        if past and (detail.get('bar_along_m') is None or detail['bar_along_m']<CAGED_ALONG_M):
            CAGED=True
            global GRIP_ALONG_M
            if detail.get('bar_along_m') is not None:GRIP_ALONG_M=float(detail['bar_along_m'])+BAR_HALF_M  # its centre
            robot.log('caged','the bar is behind the pads','bar_along_m',detail.get('bar_along_m'),'width',float(p['gripper_width_m']),'grip_along_m',GRIP_ALONG_M)
            return p
        if k==tries:break
        robot.log('on_the_pads','the bar is at the pads: open, push deeper, close again','bar_along_m',detail['bar_along_m'],
                  'width',round(float(p['gripper_width_m']),4),'try',k+1)
        F=np.array(p['flange_pose_odom'])
        robot.gripper_move(.08,.1)
        p=move(robot,F[:3,3],R,base,.6,0)
        deeper=F[:3,3]+CAGE_PUSH_M*n
        p=move(robot,deeper,R,base,1.2,0)
        p=move(robot,deeper,R,base,.4,0)
        robot.gripper_grasp(GRASP_FORCE_N,.1)
        p=wait_closed(robot,deeper,R,base)
    robot.log('not_caged','still at the pads after pushing deeper','width',float(p['gripper_width_m']))
    return p


def grasp_outcome(robot,p,target,R,base,n):
    """After the fingers settle: held (they stopped on the bar), caged (closed fully with the bar inside the hand: the
    wrist camera's check), or empty (v163's retry: open, 15 mm deeper, grasp again)."""
    global CAGED
    if DOOR in ('left','right'):
        return cage_outcome(robot,p,n,R,base)
    if DOOR in ('left','right') and p['gripper_width_m']<.006:
        # The lab fridge's handle ends up deeper than the pads: the fingers close fully in front of it and trap it,
        # which holds for the pull (the pads couldn't pull it by squeezing anyway). v163 took the closed width for an
        # empty hand and reopened (2026-11-18). The wrist camera tells a cage from an empty hand: a caged bar runs on
        # above and below the fingers nearer than the fingertips; with nothing there, those pixels see the door, beyond.
        caged,detail=bar_in_hand(robot)
        robot.log('cage_check',caged,detail)
        if caged:
            CAGED=True
            robot.log('caged','the fingers closed fully with the handle in the hand','width',p['gripper_width_m'])
            return p
    if p['gripper_width_m']<.006:
        robot.gripper_move(.08,.1)
        move(robot,target,R,base,.8,0)
        target=target+.015*n
        move(robot,target,R,base,1,0)
        robot.gripper_grasp(GRASP_FORCE_N,.1)
        p=wait_closed(robot,target,R,base)
    return p


def wrench(robot):
    """(proprio, the external force on the hand in odometry: fx fy fz) from the arm's own estimate, or (p, None)."""
    p=robot.proprio();w=p.get('ee_wrench_odom')
    return p,(None if w is None else np.asarray(w[:3],dtype=float))


def door_seen(cam,A,n0,side):
    """The door's opening angle as the camera sees it: the door's face within DOOR_SEEN_R_M of the grip point A (not
    the bar: nearer than 6 cm), its line fitted from the depth, its normal against n0 (the closed door's, into the
    fridge). Independent of where the hand holds the handle; it relies on the camera's pose (the arm's joints, the base's
    odometry). None if too few points or no clear line."""
    xyz=cloud(cam);d=xyz-np.asarray(A,float);hd=np.linalg.norm(d[:,:,:2],axis=2)
    mask=(cam['depth']>.05)&(cam['depth']<2.0)&(hd>.06)&(hd<DOOR_SEEN_R_M)&(abs(d[:,:,2])<.15)
    pts=xyz[mask][:,:2]
    if len(pts)<300:return None
    pts=pts[::max(1,len(pts)//3000)];best=None
    for a in np.linspace(0,np.pi,181,endpoint=False):
        nv=np.array([np.cos(a),np.sin(a)]);dd=pts@nv;c=np.median(dd);err=float(np.median(abs(dd-c)))
        if best is None or err<best[0]:best=(err,nv,c)
    err,nv,c=best;inl=float(np.mean(abs(pts@nv-c)<.01))
    n0=np.asarray(n0,float)[:2];n0=n0/np.linalg.norm(n0)
    ang=float(np.rad2deg(-side*np.arctan2(n0[0]*nv[1]-n0[1]*nv[0],float(n0@nv))))
    ang=(ang+30.)%180.-30.  # the normal's sign is unknown: the angle in [-30, 150)
    return {'angle_deg':round(ang,1),'err_mm':round(1000*err,1),'inliers':round(inl,2),'points':int(len(pts))}


def pull_snapshot(robot,step,angle,A=None,n0=None,side=1):
    """The wrist and pole cameras' pictures during the pull, named by the step and the angle the pull reads, and the
    door's angle each camera sees (door_seen), to check the pull's angle against the door (2026-12-07: the pull read
    85 deg, the door was at 45-50, the handle still caged). Never stops the pull."""
    for cam_name in ('wrist','pole'):
        try:
            ob=robot.observe([cam_name]);cam=ob['cameras'].get(cam_name)
            if cam is None:continue
            robot.save_image(f'pull_{step:03d}_{int(round(angle))}deg_{cam_name}',cam['rgb'])
            if A is not None and n0 is not None and cam.get('depth') is not None:
                robot.log('door_seen',cam_name,'step',step,'pull_angle',round(angle,1),door_seen(cam,A,n0,side))
        except Exception as exc:  # noqa: BLE001
            robot.log('pull_snapshot',cam_name,'failed',str(exc)[:120])


def force_pull(robot,p,n,R,side=1):
    """Open the door: the arm pulls the caged handle in along the door's arc while the base backs away and turns with
    the door (2026-11-18). The handle can only move on a circle about the hinge, so the pull is along that circle's
    tangent at the handle's current position, not along the handle's past path (that lagged: at 30 deg the door pushed
    the hand 68 N sideways while the pull along the door fell to ~0, run 1118-153450). The hinge: HINGE_R_M to the
    hinge side (side +1: left) and HINGE_DEPTH_M behind the handle, from the door's measurements and fixed for the
    pull (2026-12-07: refit to the hand's path, it followed the hand slipping round the bar); the door's push along the
    radius moves the target by at most RADIAL_MAX_M. The angle is the handle's about that hinge while the hand is on the
    door's circle; off it by OFF_ARC_M for OFF_ARC_STEPS steps, the pull stops.
    How hard: the target leads the handle along the tangent, the lead growing while the door holds (Franka's force
    estimate says how hard the door holds back) and shrinking once it moves.
    Who moves: the arm pulls the hand in toward the base, up to ARM_STROKE_M; the base does the rest, backing up and
    turning by ROBOT_TURN_FRACTION of the door's angle so the hand stays square to it. The arm is never asked to reach
    more than ARM_SLACK_M off that plan (when the base lags, the pull waits for it).
    Stops at OPEN_DEG of door angle, PULL_MAX_M of travel, PULL_MAX_S, or stuck."""
    F=np.array(p['flange_pose_odom'])
    grip=GRIP_ALONG_M
    samples=[]  # the force baseline: the estimate reads a few N at rest; hold still and average
    for _ in range(6):
        p=move(robot,F[:3,3],R,np.array(p['base_pose_odom']),.15,0)
        _,f=wrench(robot)
        if f is not None:samples.append(f)
    base_f=np.mean(samples,axis=0) if samples else np.zeros(3)
    def se2(b):
        c,s_=np.cos(b[2]),np.sin(b[2]);T=np.eye(4);T[:2,:2]=[[c,-s_],[s_,c]];T[0,3],T[1,3]=b[0],b[1];return T
    def rot(v,a):
        c,s_=np.cos(a),np.sin(a);return np.array([c*v[0]-s_*v[1],s_*v[0]+c*v[1],0.])
    nn=np.array([n[0],n[1],0.]);nn/=np.linalg.norm(nn);lat=np.array([-nn[1],nn[0],0.])
    side=1 if side>=0 else -1
    start=F[:3,3]+grip*F[:3,2];P0=start.copy();P0[2]=0.
    H=P0+side*HINGE_R_M*lat+HINGE_DEPTH_M*nn;H0=H.copy();r_model=float(np.hypot(HINGE_R_M,HINGE_DEPTH_M))
    base0=np.array(p['base_pose_odom'],dtype=float)
    F_in_base=np.linalg.inv(se2(base0))@np.array(p['flange_pose_odom'])  # the hand's posture on the base at the start
    g0=F_in_base[:3,3]+grip*F_in_base[:3,2]                              # the grip point in the base frame
    d_b=np.linalg.inv(se2(base0))[:3,:3]@(-nn)                           # "pull in", in the base frame
    robot.log('force_pull','baseline_N',np.round(base_f,2).tolist(),'grip_along_m',grip,'hinge',np.round(H[:2],3).tolist(),
              'side',side)
    def angle_of(A):  # the door's angle (deg, opening positive) from where the handle is
        u0=P0-H;u=A-H;u[2]=0.
        return float(np.rad2deg(-side*np.arctan2(u0[0]*u[1]-u0[1]*u[0],np.dot(u0,u))))
    t0=p['sim_time_s'];stuck=0;travel=0.;angle=0.;why='time';off_steps=0;off_arc=0.
    peak_resist=0.;steps=0;last_look=0;trail=[P0.copy()];prev=P0.copy()
    cmd=0.;recent=[];last_cmd=None;s_arm_prev=0.;t_prev=p['sim_time_s']  # the commanded door angle (rad): advanced at PULL_SPEED_MPS, slowed by the door's push
    while True:
        p,f=wrench(robot)
        if f is None:why='no force estimate';break
        f=f-base_f;f[2]=0.
        Fl=np.array(p['flange_pose_odom']);A=Fl[:3,3]+grip*Fl[:3,2];A[2]=0.
        ur=A-H;rr=float(np.linalg.norm(ur));ur/=rr
        t=-side*np.array([-ur[1],ur[0],0.])  # the arc's opening direction at the handle (at the start: out of the door)
        resist=float(max(0.,-np.dot(f,t)))   # f is the force ON the hand: the door holding it back pushes along -t
        f_r=float(np.dot(f,ur))              # the door's push along the radius (+: away from the hinge)
        moved=float(np.linalg.norm(A-prev))
        if moved>.004:travel+=moved;trail.append(A.copy());prev=A.copy();stuck=0
        else:stuck+=1
        # The pull: the target's door angle advances at PULL_SPEED_MPS along the arc, whatever the hand is doing, so it
        # gets as far ahead of the handle as the door needs to be pulled (up to PULL_LEAD_MAX_M); past PULL_SOFT_N of
        # resistance it slows, at PULL_MAX_N it stops, past PULL_HOLD_N it backs toward the handle. (Aiming a fixed
        # 2-3 cm ahead of the handle each step, the arm's compliance against the door's ~20 N ate the lead: 0.8 cm/s,
        # run 1118-155805.)
        now_t=p['sim_time_s'];dt=float(np.clip(now_t-t_prev,.05,.5));t_prev=now_t
        ang_A=float(np.deg2rad(angle_of(A)))
        rm=max(r_model,.2)
        recent=(recent+[moved])[-3:];moving=sum(recent)>.01  # over the last 3 steps: a door that sticks and slips moves
        lead_now=max(0.,(cmd-ang_A)*rm)
        if resist>PULL_HOLD_N:new=.5*lead_now
        else:
            v=PULL_SPEED_MPS*float(np.clip((PULL_MAX_N-resist)/(PULL_MAX_N-PULL_SOFT_N),0.,1.))
            # letting go fast: the door has its own momentum now: no lead, the arm only goes with it (16:23 and 16:38:
            # a lead left after the seal let go, Franka's reflex stopped the arm)
            if moved>LUNGE_STEP_M:new=min(lead_now,LEAD_RELEASED_M)
            elif moving:  # moving: toward LEAD_MOVING_M, eased (cut back every other step, the start was choppy: 16:33)
                new=lead_now+v*dt
                if new>LEAD_MOVING_M:new=max(LEAD_MOVING_M,lead_now-LEAD_EASE_M)
            else:
                # held: the lead grows at most LEAD_GROW_M a step (2026-11-18 16:23: it reached 10 cm in ~1 s on the
                # seal; the seal let go, the arm lunged after the target and a joint's torque tripped Franka's
                # reflex, tau_J_range_violation: the arm dropped)
                new=min(lead_now+min(v*dt,LEAD_GROW_M),PULL_LEAD_MAX_M)
        cmd=ang_A+max(0.,new)/rm
        step=(cmd-ang_A)*rr  # the lead (m)
        # The hinge stays where the door's measurements put it (HINGE_R_M, HINGE_DEPTH_M). It is no longer refit to the
        # hand's path: the hand can move without the door (run 1207-130908: the door stopped at ~30 deg, the hand
        # went on round the bar, and the fit followed it from 0.4 to 0.20 m, an impossible hinge for an 18 in door,
        # and read 80 deg). The fit is still logged, for comparison.
        if travel>=FIT_AFTER_M and len(trail)>=6 and steps%4==0:
            Q=np.array(trail)[:,:2];M=np.c_[2*Q,np.ones(len(Q))];b=(Q**2).sum(1)
            try:
                c=np.linalg.lstsq(M,b,rcond=None)[0];cr=float(np.sqrt(c[2]+c[0]**2+c[1]**2))
                robot.log('hinge_fit','radius',round(cr,3),'centre',np.round(c[:2],3).tolist(),'used',False,'hinge',np.round(H[:2],3).tolist())
            except (np.linalg.LinAlgError,ValueError):pass
        # the target: ahead along the arc by the lead, kept on the circle, moved along the radius with the door's push
        a_step=cmd-ang_A
        # on the model's circle (r_model), not the handle's current radius: following that, a few N of the estimate's
        # bias walked the target 19 cm in toward the hinge over a pull (run 1118-154537: r 0.42 -> 0.24)
        f_eff=float(np.sign(f_r)*max(0.,abs(f_r)-RADIAL_DEADBAND_N))
        comply=float(np.clip(RADIAL_M_PER_N*f_eff,-RADIAL_MAX_M,RADIAL_MAX_M))
        T=H+rot(A-H,-side*a_step)/rr*(r_model+comply);T[2]=start[2]
        # (the radius is fixed by the door's measurements: no longer walked by the radial push, which read the hand
        # slipping round the bar as a wrong radius)
        # The door's angle: the handle's angle about the measured hinge, counted only while the hand is on the door's
        # circle (no longer path length / radius: the hand's path isn't the door's once it slips). Off the circle by
        # OFF_ARC_M for OFF_ARC_STEPS steps: the hand is no longer moving the door: stop.
        off_arc=abs(rr-r_model)
        # (1207-132652: off by 4.4 cm the hand was still pulling the door, 22 N of it toward the hinge: the hand
        # follows the door along the radius, see RADIAL_MAX_M, and only far off with nothing holding it is it lost)
        angle=max(angle,angle_of(A))  # about the hinge: barely changed by where along the radius the hand sits
        if off_arc>OFF_ARC_M and resist<TUG_MIN_N and travel>=OFF_ARC_AFTER_M:off_steps+=1
        else:off_steps=0
        # who moves: the base turned with the door and placed so the arm, pulled in by its share, puts the grip on T
        # (the door's face turns -side*angle: a left-hinged door's face turns clockwise, toward the hinge side, and the
        # base goes round the arc with it, facing the handle; 2026-11-18 it turned the other way, +41 deg at 53, and backed off)
        yaw=base0[2]-side*np.deg2rad(ROBOT_TURN_FRACTION*angle)
        s_arm=min(ARM_STROKE_M,max(0.,float(F_in_base[0,3])-FLANGE_MIN_M),ARM_SHARE*travel+min(step,ARM_STROKE_M))
        s_arm=s_arm_prev=min(s_arm,s_arm_prev+ARM_IN_STEP_M)  # the arm pulls in at most this a step (16:38: 10 -> 18 cm in two)
        g_plan=g0+s_arm*d_b
        c,s_=np.cos(yaw),np.sin(yaw)
        bp=np.array([T[0]-(c*g_plan[0]-s_*g_plan[1]),T[1]-(s_*g_plan[0]+c*g_plan[1]),yaw])
        b_now=np.array(p['base_pose_odom'])
        db=bp[:2]-b_now[:2]
        if np.linalg.norm(db)>BASE_STEP_M:bp[:2]=b_now[:2]+BASE_STEP_M*db/np.linalg.norm(db)
        dyaw=(bp[2]-b_now[2]+np.pi)%(2*np.pi)-np.pi;bp[2]=b_now[2]+float(np.clip(dyaw,-BASE_TURN_RAD,BASE_TURN_RAD))
        # the arm: the grip on T, in the base frame no farther than ARM_SLACK_M from its plan (the base lagging: wait)
        Bp=se2(bp);g=np.linalg.inv(Bp)[:3,:3]@(np.r_[T[:2],0.]-np.r_[bp[:2],0.]);g[2]=g_plan[2]
        e=g-g_plan;e[2]=0.
        if np.linalg.norm(e)>ARM_SLACK_M:g=g_plan+e*ARM_SLACK_M/np.linalg.norm(e)
        Rb=Bp[:3,:3]@F_in_base[:3,:3]                 # the hand turned with the base: square to the door
        Fpos=Bp[:3,:3]@g+np.r_[bp[:2],0.]-grip*Rb[:,2]
        # The hand's command moves at most HAND_STEP_M and HAND_TURN_RAD a step from the last one, whatever the door does
        # (a jump in the handle's position is never a jump in the command: 16:38, joint_velocity_violation); and is
        # never more than HAND_BEHIND_M off the hand itself (a door swinging on carries the hand: the arm brakes it
        # gently rather than hauling it back).
        if last_cmd is not None:
            dpos=Fpos-last_cmd[0];dn=float(np.linalg.norm(dpos))
            if dn>HAND_STEP_M:Fpos=last_cmd[0]+dpos*HAND_STEP_M/dn
            dr=Rotation.from_matrix(last_cmd[1].T@Rb).as_rotvec();da=float(np.linalg.norm(dr))
            if da>HAND_TURN_RAD:Rb=last_cmd[1]@Rotation.from_rotvec(dr*HAND_TURN_RAD/da).as_matrix()
        behind=-float(np.dot(Fpos-Fl[:3,3],t))  # how far the command trails the hand along the door's opening
        if behind>HAND_BEHIND_M:Fpos=Fpos+(behind-HAND_BEHIND_M)*t
        robot.log('force_pull_step','angle',round(angle,1),'resist_N',round(resist,1),'radial_N',round(f_r,1),
                  'lead_m',round(step,3),'arm_in_m',round(float(np.dot(g-g0,d_b)),3),'travel_m',round(travel,3),
                  'r_m',round(rr,3),'off_arc_m',round(off_arc,3),'base_yaw_deg',round(float(np.rad2deg(b_now[2]-base0[2])),1),'base_xy',np.round(b_now[:2],3).tolist())
        steps+=1;peak_resist=max(peak_resist,resist)
        if travel>=TUG_TRAVEL_M and peak_resist<TUG_MIN_N and not last_look:
            last_look=steps
            held,detail=bar_in_hand(robot)
            robot.log('held_check','travel_m',round(travel,3),'peak_resist_N',round(peak_resist,1),held,detail)
            if not held or (detail.get('bar_along_m') is not None and detail['bar_along_m']>=CAGED_ALONG_M):
                why='lost the handle: it is no longer in the hand';break
        if steps%PULL_LOOK_STEPS==1:pull_snapshot(robot,steps,angle,A,nn,side)
        if angle>=OPEN_DEG:why='open';break
        if off_steps>=OFF_ARC_STEPS:why='off the arc: the hand is moving without the door';break
        if travel>=PULL_MAX_M:why='travel';break
        if p['sim_time_s']-t0>=PULL_MAX_S:why='time';break
        if stuck>=8 and (resist>=.85*PULL_MAX_N or step>=.95*PULL_LEAD_MAX_M):why='stuck: pulled hard and the door did not move';break
        if stuck>=24:why='stuck: the hand stopped moving';break
        # each step from the last command, not from where the hand is (that dropped the pull to 0 and built it up
        # again four times a second: choppy)
        p=move(robot,Fpos,Rb,bp,.25,0,frm=last_cmd);last_cmd=(Fpos.copy(),Rb.copy(),bp.copy())
    pull_snapshot(robot,steps,angle,A,nn,side)  # the door and the hand as the pull ends, before the release
    robot.log('force_pull_end',why,'angle',round(angle,1),'travel_m',round(travel,3))
    return {'ok':why=='open','reason':why,'estimated_angle_deg':round(angle,1),'travel_m':round(travel,3),
            'method':'arm pulls the caged handle along the door arc, the base backs up and turns with it'}


def base_then_arm(robot,pos,R,base,arm_seconds):
    """The base to `base` first, base only (act_base: the arm's joints held as they are, no IK), and settled; then the
    arm to (pos, R) with the base held. (2026-11-18: moved together, the arm reached out while the base was still
    driving to its standoff from the handle; carried by IK it held still in the world instead of riding on the base.)"""
    p=robot.proprio();b0=np.array(p['base_pose_odom'],dtype=float);base=np.asarray(base,dtype=float)
    dist=float(np.linalg.norm(base[:2]-b0[:2]));dyaw=float((base[2]-b0[2]+np.pi)%(2*np.pi)-np.pi)
    if dist>.005 or abs(dyaw)>.01:
        sec=max(1.5,dist/.08,abs(dyaw)/.25)
        rows=[[b0[0]+t*(base[0]-b0[0]),b0[1]+t*(base[1]-b0[1]),b0[2]+t*dyaw] for t in np.linspace(0,1,int(sec*15)+1)[1:]]
        rows+=[rows[-1]]*8  # settle
        out=robot.act_base(rows);p=out['proprio']
        for _ in range(4):  # within 1 cm of the target: else hold it a little longer
            if np.linalg.norm(np.array(p['base_pose_odom'])[:2]-base[:2])<=.01:break
            p=robot.act_base([rows[-1]]*4)['proprio']
        robot.log('base_first','moved_m',round(dist,3),'turned_deg',round(float(np.rad2deg(dyaw)),1),
                  'off_m',round(float(np.linalg.norm(np.array(p['base_pose_odom'])[:2]-base[:2])),3))
    return move(robot,pos,R,base,arm_seconds)


READY_Q = (0.0, -1.34, 0.0, -2.01, 0.0, 1.62, 0.785)  # the robot's ready position (interface/workspace.py's READY)
READY_SPEED = 0.3  # rad/s, the fastest joint, going there


def release_and_ready(robot):
    """After the pull: open the fingers and wait until they are open (wider than 7 cm, at most ~4 s), the hand held
    where it is; back the hand 10 cm straight out of the handle (the base held); then the arm to the ready position by
    its joints (a straight line in joint space), the base held."""
    p=robot.proprio();F=np.array(p['flange_pose_odom']);b=np.array(p['base_pose_odom'])
    robot.gripper_move(.08,.1)
    for k in range(16):
        p=move(robot,F[:3,3],F[:3,:3],b,.25,0)
        if p['gripper_width_m']>=.07:break
    opened=float(p['gripper_width_m'])
    robot.log('released','width',round(opened,4),'waited_s',round(.25*(k+1),2))
    if opened<.07:
        robot.log('release','the fingers did not open: staying put');return {'open':False,'width_m':opened,'ready':False}
    z=F[:3,2]/np.linalg.norm(F[:3,2])
    p=move(robot,F[:3,3]-.10*z,F[:3,:3],b,1.5,0)  # out of the handle along the hand's approach
    q0=np.array(p['arm_q'],dtype=float);q1=np.array(READY_Q)
    far=float(np.abs(q1-q0).max())
    if far>.01:
        n=max(10,int(np.ceil(far/READY_SPEED*15)))
        rows=[[*(q0+(q1-q0)*(k/n)).tolist(),0.0] for k in range(1,n+1)]+[[*q1.tolist(),0.0]]*15
        r=robot.act_joints(rows)
        for _ in range(6):  # the speed profile may move the joints slower than these rows: hold until there
            if r['steps'][-1]['pos_error_m']<.01:break
            r=robot.act_joints([[*q1.tolist(),0.0]]*15)
        err=float(r['steps'][-1]['pos_error_m'])
    else:err=far
    robot.log('ready','within_deg',round(float(np.rad2deg(err)),1))
    return {'open':True,'width_m':opened,'ready':bool(err<.02)}


def let_go(robot,p,n,R):
    """Open the fingers and back the hand 8 cm straight out from the door."""
    F=np.array(p['flange_pose_odom']);robot.gripper_move(.08,.1)
    return move(robot,F[:3,3]-.08*n,R,np.array(p['base_pose_odom']),1.2)


def recover(robot,h,n,R):
    """Reacquire a slipped bar from a fresh local observation, while retaining the hinge estimate."""
    p=robot.proprio();base=np.array(p['base_pose_odom'])
    F=np.array(p['flange_pose_odom'])
    robot.gripper_move(.08,.1)
    p=move(robot,F[:3,3]-.065*n,R,base,1.2,0)
    obs=observe(robot,['wrist'])
    cam=obs['cameras'].get('wrist')
    if cam is None or cam.get('_step',-1)<p['step']:
        robot.log('recovery_without_fresh_camera','deeper_from_last_contact',.025)
        h=h+.025*n
    else:
        robot.save_image('recovery_wrist',cam['rgb'])
        h=refine(robot,cam,h,n)
    lat=np.array([-n[1],n[0],0.])
    p=seat(robot,h,n,lat,R,base)
    robot.log('recovery_grasp',p)
    return p if (CAGED or p['gripper_width_m']>.008) else None  # (a caged handle's width is ~0)


def wrist_door_plane(cam,h,hint,hinge_side=None):
    """Fit a nearby vertical panel, excluding the bar and immediate hand region."""
    hint=np.array(hint,float);hint[2]=0
    if np.linalg.norm(hint)<.2:return None
    hint/=np.linalg.norm(hint);lat=np.array([-hint[1],hint[0],0.])
    xyz=cloud(cam);delta=xyz-h
    mask=(cam['depth']>.08)&(cam['depth']<.8)&(abs(delta[:,:,2])<.15)&(np.linalg.norm(delta[:,:,:2],axis=2)<.35)
    mask &= (abs(delta@hint)<.20)&(abs(delta@lat)>.045)
    if hinge_side is not None:
        mask &= ((delta@hint)>.015)&((delta@hint)<.12)&(hinge_side*(delta@lat)>.045)
    pts=xyz[mask]
    if len(pts)<200:return None
    pts=pts[::max(1,len(pts)//2000)]
    a0=np.arctan2(hint[1],hint[0]);best=None
    for angle in np.linspace(a0-.45,a0+.45,49):
        n=np.array([np.cos(angle),np.sin(angle)])
        d=pts[:,:2]@n;center=np.median(d);err=np.median(abs(d-center))
        if best is None or err<best[0]:best=(err,n,center)
    err,n,center=best;inliers=abs(pts[:,:2]@n-center)<.012
    if err>(.004 if hinge_side is not None else .010) or np.sum(inliers)<150 or np.mean(inliers)<(.70 if hinge_side is not None else .45):return None
    xy=pts[inliers,:2];cov=np.cov(xy.T);values,vectors=np.linalg.eigh(cov)
    nn=vectors[:,0]
    if np.dot(nn,hint[:2])<0:nn=-nn
    tangent=np.array([-nn[1],nn[0]]);dist=xy@tangent
    span=float(np.percentile(dist,90)-np.percentile(dist,10))
    if span<(.045 if hinge_side is not None else .10) or np.dot(nn,hint[:2])<np.cos(.65):return None
    residual=float(np.median(abs(xy@nn-np.median(xy@nn))))
    if hinge_side is not None and residual>.003:return None
    return np.array([nn[0],nn[1],0.]),{'residual':residual,'span':span,'fraction':float(np.mean(inliers)),'points':len(xy)}


GRASP_FORCE_N = 40.0  # set by run(force_n=): the real Franka Hand only squeezes in grasp(), not move()
INSERT_M = 0.03       # set by run(insert_m=): how far past the bar's front face the pads' middle goes (v163: 0.012)
ARRIVE_M = 0.004      # set by run(arrive_mm=): how close along the approach counts as seated before closing (v163: 0.012)
DOOR = 'auto'         # set by run(door=): 'left' / 'right' door, or 'auto' (v163: the outer bar, the hinge on its side)
CENTRAL_Y_M = 0.12   # with door= given: the pole camera's bars this near the robot's centreline are the handles' area
GRASP_Z_M = 0.80     # with door= given: the grasp height (the arm's frame), where the lab fridge's handles stand out 4-5 cm
CAGE_NEAR_M = 0.06    # bar_in_hand: the hand's inside starts this far out from the flange along the approach
CAGE_MIN_POINTS = 8000  # bar_in_hand: at least this many wrist-camera points inside the hand (a caged handle: 27-59 k,
                        # 2026-12-07; empty hands 0.5-3 k) and a bar-wide run of them across it
DINO_LONE_MAX_M = 0.01  # locate: a lone Grounding DINO handle farther than this sideways from the pole bars' median is not used
GRIP_ALONG_M = 0.10    # set when caged: the caged bar's centre out from the flange (the pull's grip point)
BAR_HALF_M = 0.0075    # half the lab fridge handle's thickness (1.5 cm), from its near face to its centre
MIN_HINGE_M = 0.35     # the pull's hinge radius never below this (each of the lab fridge's French doors is ~0.45 m wide)
TUG_TRAVEL_M = 0.03    # force_pull: after this much travel with the resistance never past TUG_MIN_N, check the handle is held
TUG_MIN_N = 6.0        # force_pull: below this the door isn't holding the hand back
# The lab fridge's left door: 18 in (0.457 m) wide, measured 2026-12-07. Where its hinge is, from the handle's path in
# run 1207-133330 (caged throughout, its first 0-42 deg): a circle of 0.438 m (the door's width, less the handle's
# ~2 cm in from its edge), 2.7 mm rms, its centre 0.385 m to the hinge side of the handle and 0.20 m behind it.
# (From the hinge "3 in behind the face" the first guess was 0.427 / 0.121: the hand ran up to 9 cm inside that circle,
# with 20-45 N sideways.)
# The right door (door=right): taken as the left's mirror image (its hinge 0.385 m to the robot's right of its handle,
# 0.20 m behind it) until a right-door pull says otherwise (its hinge_fit lines). Start it from maps/src_kitchen_work's
# fridge_right: the base then passes the island's north-east corner with ~12 cm to spare (planned 2026-12-07).
HINGE_R_M = 0.385      # force_pull: the hinge's distance to the hinge side of the handle, along the door's face
HINGE_DEPTH_M = 0.20   # force_pull: and behind the handle
FIT_AFTER_M = 0.08     # force_pull: the hand path's circle logged (not used) after this much travel
OFF_ARC_M = 0.10       # force_pull: the hand this far off the door's circle with the door not holding it (resistance under
                       # TUG_MIN_N) has lost the door (0.04 alone let go of a door still held, 1207-132652)
OFF_ARC_STEPS = 3      # force_pull: for this many steps in a row: stop
OFF_ARC_AFTER_M = 0.05 # force_pull: counted only after this much travel
DOOR_SEEN_R_M = 0.35   # door_seen: the door's face this near the grip point
PULL_LOOK_STEPS = 12   # force_pull: the wrist and pole pictures every this many steps (~3 s), and at the end
RADIAL_M_PER_N = 0.002 # force_pull: the hand moves along the radius with the door's push there, per N (0.0006: 17 N past
                       # the deadband moved it 1 cm, and the door dragged the hand 4 cm off the target, 1207-132652)
RADIAL_MAX_M = 0.08    # force_pull: at most this much (was 0.02)
ARM_STROKE_M = 0.22    # force_pull: how far the arm pulls the hand in toward the base (0.16 ran out at ~45 deg; the flange
                       # starts ~0.36 m ahead of the base: it ends no nearer than FLANGE_MIN_M)
FLANGE_MIN_M = 0.13    # force_pull: the flange kept at least this far ahead of the base's centre
ARM_SHARE = 1.0        # force_pull: the arm's share of the handle's travel until then (all of it: the arm pulls first)
ARM_SLACK_M = 0.04     # force_pull: the arm never reaches farther than this off its plan (the base lagging)
BASE_STEP_M = 0.03     # force_pull: the base's step limit (per 0.25 s)
BASE_TURN_RAD = 0.06   # force_pull: and its turn limit
PULL_MIN_N = 15.0      # force_pull: while the door moves, the lead isn't cut back unless it resists more than this
RADIAL_DEADBAND_N = 5.0 # force_pull: radial pushes below this are the estimate's bias, not the door: ignored
PULL_MOVING_MAX_M = 0.02 # force_pull: while the door moves, the lead at most this (~8 cm/s: the pace the base kept up with)
LEAD_GROW_M = 0.006     # force_pull: the lead grows at most this a step while the door doesn't move
LEAD_RELEASED_M = 0.01  # force_pull: the door let go: the lead at most this (the door's momentum does the rest)
ARM_IN_STEP_M = 0.01    # force_pull: the arm pulls in at most this a step
HAND_STEP_M = 0.025     # force_pull: the hand's command moves at most this a step (0.25 s: 10 cm/s)
HAND_TURN_RAD = 0.07    # force_pull: and turns at most this (4 deg)
HAND_BEHIND_M = 0.08    # force_pull: and never trails the hand (along the opening) by more than this
LUNGE_STEP_M = 0.02     # force_pull: the handle moving this much in a step (8 cm/s): the door let go, the lead cut at once
                        # (0.008 fired on ordinary swinging, ~1.2 cm a step: the lead cut, the door stopped, rebuilt: the
                        # arm rocked, run 1118-173235)
LEAD_EASE_M = 0.010     # force_pull: else, moving, the lead eased back at most this a step
LEAD_MOVING_M = 0.04    # force_pull: and is at most this while the door moves (a seal letting go: no lunge)
PULL_SPEED_MPS = 0.08   # force_pull: the target's speed along the door's arc while the door doesn't push back hard
PULL_STEP_M = 0.008    # force_pull: how far the handle is pulled along its path each step (~4 steps/s)
PULL_LEAD_MAX_M = 0.10  # force_pull: the longest lead (the target ahead of the handle) when the door holds
PULL_SOFT_N = 55.0     # force_pull: above this resistance the lead grows more slowly (the seal, the door's weight)
PULL_MAX_N = 80.0      # force_pull: above this the lead shrinks (35/60 N didn't break the lab fridge's seal, 2026-11-18)
PULL_HOLD_N = 95.0     # force_pull: above this no advance (the arm's collision thresholds are 100 N)
ROBOT_TURN_FRACTION = 0.8  # force_pull: the robot turns this much of the door's measured turn (lagging it)
OPEN_DEG = 85.0        # force_pull: done when the door has turned this much
PULL_MAX_M = 1.00      # force_pull: at most this much handle travel
PULL_MAX_S = 60.0      # force_pull: at most this long
CAGED_ALONG_M = 0.118 # with door= given: a bar nearer than this along the approach is behind the pads (they span 0.1216-0.1386)
CLOSED_BELOW_M = 0.07    # cage: the fingers must have closed narrower than this (open is ~0.078)
CAGED_WIDTH_MAX_M = 0.025  # cage: and narrower than this to be past the bar (on it: 0.0373; behind it: 0.014-0.015, 2026-12-07)
SHIFT_BACK_M = 0.10     # seat: with both handles in the hand, how far out (past the fingertips) before moving across
AIM_CORRECTION = np.zeros(3)  # the sideways correction a try's wrist view found, kept for the next try
GRASP_TRIES = 3       # with door= given: grasps tried (each from the pre-grasp, re-aimed) before giving up
CAGE_PUSH_M = 0.025   # with door= given: how much deeper each retry pushes when the fingers stop on the bar
CAGED = False         # set by seat(): the handle caged behind the closed pads (door= given), not squeezed
OPEN_HALF_M = 0.039   # half the open hand's width (0.078 m): the fingers' inner faces from the hand's centre line
CLOSE_LOOK_MAX_M = 0.03  # seat(): the closer look may move the aim sideways at most this much
FINGER_T_M = 0.010     # a stock Franka finger's thickness across the closing direction (its middle goes in the seam)
SEAM_GAP_M = 0.004     # with the neighbouring handle unseen: the seam's middle this far past the handle's edge
MIN_BAR_M = 0.014     # with door= given: a handle in the wrist view is at least this wide (the lab fridge's: ~2 cm)
TIP_M = 0.1395        # the stock fingertips, out from the flange along its z (robot.yaml hand_m): the wrist view keeps what is beyond them
REFINE_MAX_M = 0.06   # the wrist refinement may move the bar at most this far along the approach


def nearer_roll(robot, R, label):
    """R, or R turned 180 degrees about the approach (the flange's z): the hand closes across the bar the same either
    way (the Franka Hand is symmetric), so take the one nearer the hand's current orientation. v163 always took R,
    which could swing the wrist half a turn for nothing (2026-11-18)."""
    F = np.array(robot.proprio()['flange_pose_odom'])[:3, :3]
    flipped = R @ Rotation.from_euler('z', 180, degrees=True).as_matrix()
    def away(Q): return float(Rotation.from_matrix(F.T @ Q).magnitude())
    pick = flipped if away(flipped) < away(R) else R
    robot.log('roll', label, 'kept' if pick is R else 'flipped 180', round(away(R), 3), round(away(flipped), 3))
    return pick


def upper_right_view(robot):
    """From tucked ready at the right-door station, move to a wrist view short of the bar."""
    p = robot.proprio()
    if np.max(np.abs(np.asarray(p["arm_q"]) - READY_Q)) > .08 or p["gripper_width_m"] < .07:
        return {"ok": False, "reason": "upper handle view requires tucked ready and open fingers"}
    # Measured joints at the first wrist review in the successful Dec 8 opening.
    target = np.array([.0012, -1.0704, .0051, -2.4405, .0224, 2.9347, .7687])
    start = np.asarray(p["arm_q"])
    ticks = int(np.ceil(np.max(np.abs(target - start)) / min(READY_SPEED/15, p["joint_step_limit_rad"])))
    rows = [[*q, 0.] for q in np.linspace(start, target, ticks+1)[1:]]
    state = robot.act_joints(rows + [[*target, 0.]] * 15)["proprio"]
    if np.max(np.abs(np.asarray(state["arm_q"]) - target)) > .04:
        return {"ok": False, "reason": "upper handle viewing posture not reached"}
    return guided_right(robot)


def guided_right(robot):
    """Supervise the final grasp from the current hand pose, then use the standard right-hinge pull."""
    global GRIP_ALONG_M
    p = robot.proprio()
    if p["gripper_width_m"] < .07:
        return {"ok": False, "reason": "guided approach requires open fingers"}
    F = np.array(p["flange_pose_odom"])
    R = F[:3, :3]
    if abs(F[2, 3] - GRASP_Z_M) > .05:
        return {"ok": False, "reason": "guided grasp is outside the upper handle height",
                "height_m": float(F[2, 3]), "recovery": "Run stage=open, door=right from a clear empty-hand standoff."}
    n = R[:, 2].copy()
    heading = p["base_pose_odom"][2]
    if np.dot(n[:2], [np.cos(heading), np.sin(heading)]) < .85 or abs(n[2]) > .2:
        return {"ok": False, "reason": "hand must face the closed door"}
    n[2] = 0.
    n /= np.linalg.norm(n)
    base = np.array(p["base_pose_odom"])
    for i in range(10):
        inside, detail = bar_in_hand(robot)
        robot.log("guided_look", inside, detail)
        choice = robot.request_review("Inspect the upper right bar. Approve closes the hand. "
                                     "Reposition in odom XY (forward and left), or return to stop.",
                                     ["approve", "reposition", "return"], cameras=("wrist", "pole"))
        if choice["action"] == "return":
            return {"ok": False, "reason": "approach ended at review"}
        if choice["action"] == "approve":
            break
        target = np.array(robot.proprio()["flange_pose_odom"])[:3, 3].copy()
        target[:2] += choice["offset_xy_m"]
        move(robot, target, R, base, 1.2)
    else:
        return {"ok": False, "reason": "alignment review limit"}
    robot.gripper_grasp(GRASP_FORCE_N, .1)
    F = np.array(robot.proprio()["flange_pose_odom"])
    p = wait_closed(robot, F[:3, 3], R, base)
    inside, detail = bar_in_hand(robot)
    choice = robot.request_review("Verify the upper right handle is captured and the swing is clear. "
                                  "Approve starts the coordinated pull. Return opens the fingers in place.",
                                  ["approve", "return"], cameras=("wrist", "pole"))
    p = robot.proprio()
    status = p.get("gripper_status") or {}
    if (choice["action"] != "approve" or status.get("result") != "held" or status.get("busy")
            or not .003 < p["gripper_width_m"] < CLOSED_BELOW_M or not inside or not isinstance(detail, dict)
            or len(detail["bars_left_m"]) != 1 or detail["bar_along_m"] is None
            or detail["bar_along_m"] >= CAGED_ALONG_M):
        robot.gripper_move(.08, .1)
        return {"ok": False, "reason": "grasp unconfirmed; requested opening in place", "grip": status, "depth": detail}
    GRIP_ALONG_M = detail["bar_along_m"] + BAR_HALF_M
    out = force_pull(robot, p, n, R, side=-1)
    out["released"] = release_and_ready(robot)
    out["hand_arc_deg"] = out.get("estimated_angle_deg")
    if out["released"]["ready"]:
        review = robot.request_review("After release, is the right door resting open far enough to reach the shelf? "
                                     "The angle estimate tracks the hand, and the door may swing after release.",
                                     ["approve", "return"], cameras=("pole", "wrist"))
        out["visual_open"] = review["action"] == "approve"
        out["ok"] = out["visual_open"]
        if not out["visual_open"]:
            out["reason"] = "right door opening not visually confirmed"
        elif out["reason"] != "open":
            out["pull_stop_reason"] = out["reason"]
            out["reason"] = "right door visually confirmed open"
    else:
        out["ok"] = False
        out["reason"] = "release or retraction incomplete"
    return out


def run(robot, force_n: float = 40.0, insert_m: float = 0.03, arrive_mm: float = 4.0, door: str = 'auto', stage: str = 'open', review_handle: bool = False):
    global GRASP_FORCE_N, INSERT_M, ARRIVE_M, DOOR
    GRASP_FORCE_N = float(force_n)
    INSERT_M = float(np.clip(insert_m, 0.0, 0.06))
    ARRIVE_M = float(np.clip(arrive_mm, 1.0, 15.0)) / 1000
    DOOR = str(door).lower()
    if stage == 'survey':
        view = robot.observe(['pole', 'wrist'])
        for name, cam in view['cameras'].items():
            robot.save_image('fridge_' + name, cam['rgb'])
        return {'ok': True, 'stage': 'survey'}
    if stage == 'guided_right' and DOOR == 'right':
        return guided_right(robot)
    if stage != 'open':
        return {'ok': False, 'reason': 'unknown fridge stage'}
    global CAGED
    CAGED = False
    if DOOR not in ('auto', 'left', 'right'):
        return {'ok': False, 'reason': f"door must be left, right or auto, not {door!r}"}
    robot.log('settings', {'force_n': GRASP_FORCE_N, 'insert_m': INSERT_M, 'arrive_m': ARRIVE_M, 'door': DOOR})
    # Clear the initial occluding hand and orient it before visual selection.
    LAST_CAMERAS.clear()
    first=observe(robot,['pole'])
    # Allow the ordinary preparation to recover an unavailable initial camera.
    initial=robot.proprio()
    # No preparation pose: the pole view above is taken where the robot starts (run_real put the arm at ready), and the
    # approach below goes from there. (v163's pose 0.32 m out put the hand against the door from the start place,
    # 2026-11-18.) The hand held where it is while the fingers open.
    F0=np.array(initial['flange_pose_odom']);B0=np.array(initial['base_pose_odom'])
    # the fingers must open wide: a hand homed while something blocked its fingers takes that width as its widest and
    # never opens past it (2026-11-18: 6.03 cm all afternoon, its "open" commands cut to that by the driver)
    robot.gripper_move(.08,.1)
    for k in range(12):
        pw=move(robot,F0[:3,3],F0[:3,:3],B0,.25)['gripper_width_m']
        if pw>=.07:break
    robot.log('fingers_open','width',round(float(pw),4))
    if pw < .07:
        return {"ok": False, "reason": "open width below 70 mm", "width_m": float(pw),
                "gripper_status": robot.proprio().get("gripper_status"),
                "recovery": "Use onboard.gripper_recovery --release, inspect the hand, then --rehome-empty if unhomed."}
    obs=observe(robot,['pole'])
    views=[]
    # On the real robot the second pole view is blocked by the arm in its preparation pose (2026-11-18: its "bars"
    # were the arm's edges and pulled the aim off and too deep): use the first view alone when it's there.
    for observation in ([first] if first['cameras'].get('pole') is not None else [obs]):
        cam=observation['cameras'].get('pole')
        if cam is not None and not any(cam is v for v in views):views.append(cam)
    robot.log('pole_views','first only' if len(views)==1 and first['cameras'].get('pole') is not None else 'after preparation')
    if not views:return {'ok':False,'reason':'pole camera unavailable before and after preparation'}
    for i,cam in enumerate(views):robot.save_image('initial_pole_'+str(i),cam['rgb'])
    for detection_attempt in range(3):
        try:
            h,n,lateral,side,radius=locate(robot,views)
            break
        except ValueError as exc:
            if DOOR != "right":
                return {"ok": False, "reason": str(exc)}
            actions = ["approve", "retry", "return"] if detection_attempt < 2 else ["approve", "return"]
            decision = robot.request_review(
                "Right handle uncertain. Confirm the base faces the closed right door and the approach is clear. "
                "Approve moves to the demonstrated upper wrist viewing pose for another review before gripping.",
                actions, cameras=("pole", "wrist"))
            if decision["action"] == "approve":
                return upper_right_view(robot)
            if decision["action"] != "retry":
                return {"ok": False, "reason": "handle localization ended at review"}
            fresh = observe(robot, ["pole"])["cameras"].get("pole")
            if fresh is None:
                return {"ok": False, "reason": "pole camera unavailable"}
            views = [fresh]
    # Closing direction is horizontal, across a vertical bar.
    R=Rotation.from_euler('z',np.arctan2(n[1],n[0])).as_matrix() @ Rotation.from_euler('y',90,degrees=True).as_matrix() @ Rotation.from_euler('z',45,degrees=True).as_matrix()
    R=nearer_roll(robot,R,'grasp')  # (every later pose is R turned about the vertical: this choice carries through)
    base=np.array(obs['proprio']['base_pose_odom'])
    base[:2]=(h-.48*n)[:2]
    global AIM_CORRECTION
    AIM_CORRECTION=np.zeros(3)
    h0=h.copy()
    for attempt in range(GRASP_TRIES):
        # Each try starts from the pre-grasp with the fingers open, a fresh wrist view re-aiming the hand: a missed or
        # pad-held handle (with door= given), or one that slipped out in the first pull, is grasped again.
        CAGED=False;h=h0.copy()+AIM_CORRECTION  # (DINO's point, corrected by what an earlier try's wrist view saw)
        if attempt:robot.log('regrasp','attempt',attempt+1,'of',GRASP_TRIES,'why',why)
        robot.gripper_move(.08,.1)  # open before the approach (v163 opened only on a retry: a closed hand pushed on the bar)
        p=base_then_arm(robot,h-(.129+.12)*n,R,base,6)
        obs=observe(robot,['wrist'])
        for k in range(3):  # a frame from after the hand stopped: else the refinement was skipped (2026-11-18: the hand went
            cam=obs['cameras'].get('wrist')  # to DINO's aim, the seam between the handles)
            if cam is not None and cam['_step']>=p['step']:break
            robot.log('pregrasp_wrist_stale','retry',k+1)
            F_=np.array(p['flange_pose_odom']);move(robot,F_[:3,3],R,base,.3);obs=observe(robot,['wrist'])
        for name,cam in obs['cameras'].items():robot.save_image('pregrasp_'+name,cam['rgb'])
        robot.log('pregrasp',p)
        closed_plane=None
        if 'wrist' in obs['cameras'] and obs['cameras']['wrist']['_step']>=p['step']:
            plane=wrist_door_plane(obs['cameras']['wrist'],h,n)
            if plane is not None and plane[1]['residual']<=.003:
                closed_plane=plane[0]
                robot.log('closed_wrist_plane',closed_plane.tolist(),plane[1])
        if 'wrist' in obs['cameras'] and obs['cameras']['wrist']['_step']>=p['step']:
            h=refine(robot,obs['cameras']['wrist'],h,n)
        if DOOR == "right":
            return guided_right(robot)
        p=seat(robot,h,n,lateral,R,base)
        robot.log('grasp',p)
        initial_recoveries=0
        if p['gripper_width_m']<.006 and p['sim_time_s']<60 and not CAGED:
            initial_recoveries=1
            robot.log('retry_empty_initial_grasp')
            recovered=recover(robot,h,n,R)
            if recovered is not None:p=recovered
        if p['gripper_width_m']<.006 and not CAGED:
            why='empty grasp after seating retry'
            if attempt+1<GRASP_TRIES:let_go(robot,p,n,R);continue
            return {'ok':False,'reason':why,'attempts':attempt+1}
        if DOOR in ('left','right') and not CAGED:
            # a squeeze on the pads can't open the lab fridge: let go and back off rather than pull with it
            why='not caged';let_go(robot,p,n,R)
            if attempt+1<GRASP_TRIES:continue
            return {'ok':False,'reason':'the handle was not caged (held on the pads or missed) in '+str(GRASP_TRIES)+' tries: released and backed off',
                    'width_m':float(p['gripper_width_m']),'attempts':attempt+1}
        if review_handle and CAGED:
            reply = robot.request_review(f"Confirm that the fingers surround the {DOOR} door handle and "
                                         "the door swing is clear before pulling. Return releases and backs off.",
                                         ["approve", "return"], cameras=("pole", "wrist"))
            p = robot.proprio()
            if reply["action"] != "approve" or not p["gripper_closed_cmd"] or p["gripper_width_m"] >= CLOSED_BELOW_M:
                let_go(robot,p,n,R)
                return {"ok": False, "reason": "handle unconfirmed; released before pull"}
        if CAGED and p.get('ee_wrench_odom') is not None:
            out=force_pull(robot,p,n,R,side);out['attempts']=attempt+1
            if out['reason'].startswith('lost the handle') and attempt+1<GRASP_TRIES:
                why=out['reason'];let_go(robot,robot.proprio(),n,R);continue
            out['released']=release_and_ready(robot)
            return out
        break  # (door=auto, not caged: v163's pull below)
    # Follow the observed hand, allowing radial compliance, and identify the hinge radius.
    # The grip point: the pads' middle (0.129 m out), or for a caged handle where the wrist camera saw the bar, nearer
    # the flange (2026-11-18: tracking the pads, 4 cm past a caged bar, made each wrist turn swing the hand around the
    # handle; the circle fit read the swing as a shrinking hinge radius, 0.5 -> 0.28 m, and the arcs tightened).
    grip=GRIP_ALONG_M if CAGED else .129
    robot.log('pull_grip_point',grip,'caged',CAGED)
    F=np.array(p['flange_pose_odom'])
    start=F[:3,3]+grip*F[:3,2]
    points=[]
    radius0=radius
    held_width=float(p['gripper_width_m'])
    offset=side*radius*lateral
    prior=offset.copy()
    angle=0.
    lead=.035
    previous=start.copy()
    stalled=0
    attempts=initial_recoveries
    last_good=start.copy()
    side_evidence=0
    side_corrected=False
    plane_count=0
    visual_open=False
    visual_angle=None
    for k in range(90):
        if p['sim_time_s']>=84:break
        F=np.array(p['flange_pose_odom'])
        actual=F[:3,3]+grip*F[:3,2]
        if p['gripper_width_m']>.008:last_good=actual.copy()
        motion=float(np.linalg.norm(actual[:2]-previous[:2]))
        previous=actual.copy()
        if k>1:
            if motion<.004:
                stalled+=1;lead=min(.10,lead+.008)
            else:
                stalled=0;lead=max(.035,lead*.92)
        if not points or np.linalg.norm(actual[:2]-points[-1][:2])>.008:
            points.append(actual.copy())
        displacement=actual-start
        contradicts=(np.dot(displacement,n)<-.10 and side*np.dot(displacement,lateral)<-.035
                     and p['gripper_width_m']>.010 and angle<60)
        side_evidence=side_evidence+1 if contradicts else 0
        if side_evidence>=2 and not side_corrected:
            old_side=side;side=-side;side_corrected=True
            offset=side*radius*lateral;prior=offset.copy()
            stalled=0;lead=.035
            robot.log('hinge_side_corrected_from_motion',old_side,side,'displacement',displacement.tolist())
            # Let tangent-guided orientation and ordinary short targets absorb the correction.
        if len(points)>8 and np.linalg.norm(actual[:2]-start[:2])>.18:
            delta=np.array(points)-start
            A=2*delta[:,:2]
            B=np.sum(delta[:,:2]**2,axis=1)
            weight=.0001
            fitted=np.linalg.solve(A.T@A+weight*np.eye(2),A.T@B+weight*prior[:2])
            if .18<np.linalg.norm(fitted)<1.1 and np.dot(fitted,side*lateral[:2])>.15:
                offset[:2]=.85*offset[:2]+.15*fitted
                radius=np.linalg.norm(offset[:2])
                if radius<MIN_HINGE_M:  # a door's hinge can't come nearer than its width allows: the fit is the hand slipping
                    offset[:2]*=MIN_HINGE_M/radius;radius=MIN_HINGE_M
        pivot=start+offset
        rv=actual-pivot
        r0=start-pivot
        theta=-side*np.arctan2(r0[0]*rv[1]-r0[1]*rv[0],np.dot(r0[:2],rv[:2]))
        angle=float(np.rad2deg(theta))
        current_visual=None
        if closed_plane is not None and angle>75 and plane_count<8 and p['gripper_width_m']>.008:
            plane_count+=1
            try:
                plane_obs=robot.observe(['wrist'])
                plane=wrist_door_plane(plane_obs['cameras']['wrist'],actual,F[:3,2],side)
                if plane is not None:
                    nn=plane[0]
                    visual_angle=float(-side*np.rad2deg(np.arctan2(closed_plane[0]*nn[1]-closed_plane[1]*nn[0],np.dot(closed_plane[:2],nn[:2]))))
                    robot.log('visual_opening_angle',visual_angle,'hand_angle',angle,'capture_step',plane_obs['proprio']['step'],'quality',plane[1])
                    current_visual=visual_angle
                    if visual_angle>=88:
                        fresh=robot.proprio();FF=np.array(fresh['flange_pose_odom'])
                        p=move(robot,FF[:3,3],FF[:3,:3],np.array(fresh['base_pose_odom']),1.0,0)
                        visual_open=True
                        robot.log('visual_open_hold',visual_angle,'width',p['gripper_width_m'])
                        break
                else:robot.log('visual_plane_unavailable',angle)
            except RuntimeError as exc:robot.log('visual_camera_error',str(exc))
        if angle>88 and held_width>.008 and p['gripper_width_m']>max(1.4*held_width,held_width+.010):
            robot.log('open_grip_widening',angle,'initial_width',held_width,'width',p['gripper_width_m'])
            break
        if angle>=103:break
        if angle>88 and stalled>=5:
            robot.log('open_stop',angle,'stalled',stalled)
            break
        if p['gripper_width_m']<.006 and not CAGED:
            robot.log('lost_grasp',k,angle)
            if attempts<2 and p['sim_time_s']<64 and angle<80:
                attempts+=1
                rgood=last_good-pivot
                nr=side*np.array([-rgood[1],rgood[0],0.]);nr/=np.linalg.norm(nr)
                yaw_r=np.arctan2(nr[1],nr[0])-np.arctan2(n[1],n[0])
                Rr=Rotation.from_euler('z',yaw_r).as_matrix()@R
                newp=recover(robot,last_good,nr,Rr)
                if newp is not None:
                    p=newp;points=[start.copy()];stalled=0;lead=.035;held_width=float(p['gripper_width_m'])
                    F=np.array(p['flange_pose_odom']);previous=F[:3,3]+grip*F[:3,2]
                    last_good=previous.copy()
                    continue
            break
        da=float(np.clip(lead/max(np.linalg.norm(rv[:2]),.20),.04,.25))
        if current_visual is not None and current_visual>82:
            da=min(da,max(np.deg2rad(.4),np.deg2rad(88.5-current_visual)))
            robot.log('visual_final_approach',current_visual,'increment_deg',float(np.rad2deg(da)))
        rot_step=Rotation.from_euler('z',-side*da).as_matrix()
        hp=pivot+rot_step@rv
        rvnext=hp-pivot
        nn=side*np.array([-rvnext[1],rvnext[0],0.]);nn/=np.linalg.norm(nn)
        tool_nn=nn.copy()
        if len(points)>=5:
            velocity=points[-1]-points[-5];velocity[2]=0
            distance=np.linalg.norm(velocity)
            if .025<distance<.20:
                tangent=-velocity/distance
                tangent=Rotation.from_euler('z',-side*.04).as_matrix()@tangent
                if np.dot(tangent,nn)>.6:
                    tool_nn=.4*nn+.6*tangent;tool_nn/=np.linalg.norm(tool_nn)
        yaw=np.arctan2(tool_nn[1],tool_nn[0])-np.arctan2(n[1],n[0])
        turn=Rotation.from_euler('z',yaw).as_matrix()
        RR=turn@R
        bp=np.array([*(hp-.48*n-side*.10*np.clip((theta+da)/(np.pi/2),0,1)*lateral)[:2],-side*.5*(theta+da)])
        if side>0:
            bp=np.array([*(hp-.48*nn)[:2],np.arctan2(nn[1],nn[0])])
        p=move(robot,hp-grip*tool_nn,RR,bp,.45,0)
        robot.log('adaptive_pull',k,'angle',angle,'radius',radius,'width',p['gripper_width_m'])
    robot.log('pull_final_state',p)
    return {'ok':bool(visual_open or angle>=85),'estimated_angle_deg':round(angle,1),'visual_angle_deg':visual_angle,'recoveries':attempts,
            'reason':'RGB-D plane or proprioceptive hinge estimate; no simulator angle used'}
