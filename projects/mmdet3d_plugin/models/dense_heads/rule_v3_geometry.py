"""Detached Rule-4 geometry in PETR's native LiDAR box convention."""
import torch
from mmdet3d.core.bbox import LiDARInstance3DBoxes


def _boxes(boxes):
    return LiDARInstance3DBoxes(boxes[:,:7],box_dim=7,origin=(.5,.5,.5))


@torch.no_grad()
def project_rectangles(boxes, matrix, shape):
    """Clip box edges at depth .1 then image-clip their projected AABB.

    Uses framework corners so yaw and dimensions follow PETR's LiDAR encoding,
    rather than assuming the nuScenes global quaternion convention.
    """
    if not boxes.numel():
        return boxes.new_zeros((0,4)),torch.zeros(0,device=boxes.device,dtype=torch.bool)
    xyz=_boxes(boxes).corners
    homogeneous=torch.cat((xyz,torch.ones_like(xyz[:,:,:1])),dim=-1)
    projection=homogeneous@torch.as_tensor(matrix,device=boxes.device,dtype=boxes.dtype).T
    edges=torch.tensor([[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],
                        [0,4],[1,5],[2,6],[3,7]],device=boxes.device)
    a,b=projection[:,edges[:,0]],projection[:,edges[:,1]]
    crossing=(a[:,:,2]<.1)!=(b[:,:,2]<.1)
    denominator=b[:,:,2]-a[:,:,2]
    safe=torch.where(denominator.abs()>1e-12,denominator,torch.ones_like(denominator))
    fraction=(.1-a[:,:,2])/safe
    intersections=a+fraction[:,:,None]*(b-a)
    points=torch.cat((projection,intersections),dim=1)
    valid=torch.cat((projection[:,:,2]>=.1,crossing),dim=1)
    uv=points[:,:,:2]/points[:,:,2:3].clamp(min=.1)
    valid &= torch.isfinite(uv).all(-1)
    low=uv.masked_fill(~valid[:,:,None],float('inf')).amin(1)
    high=uv.masked_fill(~valid[:,:,None],float('-inf')).amax(1)
    rectangle=torch.cat((low,high),dim=1)
    height,width=shape[:2]
    rectangle[:,0::2]=rectangle[:,0::2].clamp(0,float(width))
    rectangle[:,1::2]=rectangle[:,1::2].clamp(0,float(height))
    visible=valid.any(1)&torch.isfinite(rectangle).all(1)&((rectangle[:,2:]-rectangle[:,:2])>0).all(1)
    rectangle[~visible]=0
    return rectangle,visible


def _area(poly):
    return abs(sum(poly[i][0]*poly[(i+1)%len(poly)][1]-poly[i][1]*poly[(i+1)%len(poly)][0]
                   for i in range(len(poly))))/2 if len(poly)>=3 else 0.


def _intersection(subject,clip):
    # Same convex-polygon clipping as the original validation Rule-4 analysis.
    for i,a in enumerate(clip):
        b=clip[(i+1)%len(clip)]
        def side(p):return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])
        if not subject:break
        output=[];previous=subject[-1]
        for current in subject:
            sp,sc=side(previous),side(current)
            if (sp>=-1e-10)!=(sc>=-1e-10):
                t=sp/(sp-sc)
                output.append((previous[0]+t*(current[0]-previous[0]),previous[1]+t*(current[1]-previous[1])))
            if sc>=-1e-10:output.append(current)
            previous=current
        subject=output
    return subject


def _cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def _torch_intersection_area(pred_corners,gt_corners):
    """Convex rectangle intersection using standard PyTorch operators only.

    Intersection vertices are contained input corners plus edge crossings.
    Sort them around their centroid to obtain the convex intersection polygon.
    Duplicate/collinear vertices contribute zero extra area. Input is CCW.
    """
    pe=torch.roll(pred_corners,-1,dims=1)-pred_corners
    ge=torch.roll(gt_corners,-1,dims=1)-gt_corners
    a=pred_corners[:,None,:,None,:]
    b=gt_corners[None,:,None,:,:]
    r=pe[:,None,:,None,:];s=ge[None,:,None,:,:]
    offset=b-a
    denominator=_cross(r,s)
    nonparallel=denominator.abs()>1e-8
    safe=torch.where(nonparallel,denominator,torch.ones_like(denominator))
    t=_cross(offset,s)/safe
    u=_cross(offset,r)/safe
    crossing=nonparallel&(t>=0)&(t<=1)&(u>=0)&(u<=1)
    intersection=(a+t[...,None]*r).flatten(2,3)
    # Test every prediction corner against all GT edges and vice versa.
    pred_inside=(_cross(s,a-b)>=-1e-7).all(dim=3)
    gt_inside=(_cross(r,b-a)>=-1e-7).all(dim=2)
    rows,cols=pred_corners.size(0),gt_corners.size(0)
    points=torch.cat((pred_corners[:,None].expand(rows,cols,4,2),
                      gt_corners[None].expand(rows,cols,4,2),intersection),dim=2)
    valid=torch.cat((pred_inside,gt_inside,crossing.flatten(2,3)),dim=2)
    count=valid.sum(2)
    points=points.masked_fill(~valid[...,None],0.)
    center=points.sum(2)/count.clamp(min=1)[...,None]
    points=points-center[:,:,None,:]
    angle=torch.atan2(points[...,1],points[...,0]).masked_fill(~valid,float('inf'))
    order=angle.argsort(dim=2)
    ordered=points.gather(2,order[...,None].expand(rows,cols,24,2))
    position=torch.arange(24,device=points.device)[None,None,:].expand(rows,cols,24)
    next_index=(position+1)%count.clamp(min=1)[...,None]
    following=ordered.gather(2,next_index[...,None].expand(rows,cols,24,2))
    area=(_cross(ordered,following)*(position<count[...,None]).to(points.dtype)).sum(2).abs()/2
    return torch.where(count>=3,area,torch.zeros_like(area))


@torch.no_grad()
def iou3d(pred, gt):
    """GPU PyTorch geometry; independent exact CPU polygon reference.

    Do not call LiDARInstance3DBoxes.overlaps: its legacy custom CUDA extension
    may lack a kernel for the allocated GPU architecture.
    """
    out=pred.new_zeros((pred.size(0),gt.size(0)))
    if not pred.numel() or not gt.numel():return out
    valid_pred=torch.isfinite(pred[:,:7]).all(1)&(pred[:,3:6]>0).all(1)
    valid_gt=torch.isfinite(gt[:,:7]).all(1)&(gt[:,3:6]>0).all(1)
    pi=torch.nonzero(valid_pred,as_tuple=False).flatten();gi=torch.nonzero(valid_gt,as_tuple=False).flatten()
    if not pi.numel() or not gi.numel():return out
    p,g=_boxes(pred[pi]),_boxes(gt[gi])
    if pred.is_cuda:
        pc=p.corners[:,[0,4,7,3],:2];gc=g.corners[:,[0,4,7,3],:2]
        values=out.new_zeros((len(pi),len(gi)))
        # Bound the temporary vertex tensor, including dense training frames.
        chunk=max(1,min(128,32768//max(1,len(gi))))
        gb=gt[gi]
        for start in range(0,len(pi),chunk):
            end=min(start+chunk,len(pi));pb=pred[pi[start:end]]
            area=_torch_intersection_area(pc[start:end],gc)
            height=(torch.minimum(pb[:,None,2]+pb[:,None,5]/2,gb[None,:,2]+gb[None,:,5]/2)-
                    torch.maximum(pb[:,None,2]-pb[:,None,5]/2,gb[None,:,2]-gb[None,:,5]/2)).clamp(min=0)
            intersection=area*height
            union=pb[:,None,3:6].prod(-1)+gb[None,:,3:6].prod(-1)-intersection
            values[start:end]=(intersection/union.clamp(min=1e-8)).clamp(0,1)
    else:
        pc=p.corners[:,[0,4,7,3],:2].tolist();gc=g.corners[:,[0,4,7,3],:2].tolist()
        values=out.new_zeros((len(pi),len(gi)))
        for i,polygon in enumerate(pc):
            for j,target in enumerate(gc):
                area=_area(_intersection(polygon,target))
                pb,gb=pred[pi[i]],gt[gi[j]]
                height=max(0.,min(float(pb[2]+pb[5]/2),float(gb[2]+gb[5]/2))-
                           max(float(pb[2]-pb[5]/2),float(gb[2]-gb[5]/2)))
                volume=area*height
                values[i,j]=volume/max(float(pb[3:6].prod()+gb[3:6].prod())-volume,1e-8)
    out[pi[:,None],gi[None,:]]=values
    return out
