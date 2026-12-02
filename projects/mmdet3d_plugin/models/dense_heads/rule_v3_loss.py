"""Conservative HM refinement, ray regression and categorized batch ranking."""
import torch
import torch.distributed as dist
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from mmdet.core.bbox.assigners import AssignResult

from .ray_rule_loss import _pairwise_iou
from .rule_v3_geometry import project_rectangles as _project_rectangles, iou3d
from ...core.bbox.util import denormalize_bbox


class _GatherLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.rank = dist.get_rank()
        ctx.rows = value.size(0)
        buffers = [torch.empty_like(value) for _ in range(dist.get_world_size())]
        dist.all_gather(buffers, value.contiguous())
        return torch.cat(buffers, dim=0)

    @staticmethod
    def backward(ctx, gradient):
        # Every rank evaluates the global objective. Sum its output gradients
        # before slicing; later DDP averaging yields the global-batch derivative.
        gradient = gradient.contiguous().clone()
        dist.all_reduce(gradient)
        return gradient[ctx.rank*ctx.rows:(ctx.rank+1)*ctx.rows]


def gather_rank_batch(logits, targets, qualities, cross_gpu, negative_weights):
    if not (cross_gpu and dist.is_available() and dist.is_initialized()
            and dist.get_world_size() > 1):
        return logits, targets, qualities, negative_weights
    size = torch.tensor([logits.size(0)], device=logits.device, dtype=torch.long)
    sizes = [torch.zeros_like(size) for _ in range(dist.get_world_size())]
    dist.all_gather(sizes, size)
    maximum = max(int(x.item()) for x in sizes)
    padded = F.pad(logits, (0, 0, 0, maximum-logits.size(0)))
    metadata = torch.cat((targets.to(logits.dtype)[:,None], qualities.detach()[:,None],
                          negative_weights.detach()), dim=1)
    metadata = F.pad(metadata, (0, 0, 0, maximum-logits.size(0)), value=-2)
    buffers = [torch.empty_like(metadata) for _ in sizes]
    dist.all_gather(buffers, metadata.contiguous())
    all_meta = torch.cat(buffers, 0)
    all_logits = _GatherLogits.apply(padded)
    valid = all_meta[:, 0] != -2
    return all_logits[valid], all_meta[valid, 0].long(), all_meta[valid, 1], all_meta[valid, 2:]


@torch.no_grad()
def frame_geometry(pred, gt, meta):
    """Use one GT-selected camera for every candidate's IoU and ray errors."""
    area = gt.new_zeros(gt.size(0))
    directions = gt.new_zeros((gt.size(0), 2))
    valid = torch.zeros(gt.size(0), device=gt.device, dtype=torch.bool)
    overlaps=gt.new_zeros((pred.size(0),gt.size(0)))
    competitors=torch.zeros_like(overlaps)
    pred_valid=torch.zeros(pred.size(0),device=gt.device,dtype=torch.bool)
    for matrix, shape in zip(meta['lidar2img'], meta['img_shape']):
        rectangle, visible = _project_rectangles(gt, matrix, shape)
        pred_rect, pred_visible = _project_rectangles(pred, matrix, shape)
        pred_valid |= pred_visible
        footprint = (rectangle[:, 2:]-rectangle[:, :2]).clamp(min=0).prod(-1)
        camera = torch.as_tensor(matrix, device=gt.device, dtype=gt.dtype)
        origin = torch.linalg.inv(camera)[:2, 3]
        ray = gt[:, :2]-origin[None]
        length = ray.norm(dim=-1)
        choose = visible & (length > 1e-6) & (footprint > area)
        directions[choose] = ray[choose]/length[choose, None]
        area[choose] = footprint[choose]
        pair_iou=_pairwise_iou(pred_rect,rectangle)
        pair_iou*=pred_visible[:,None]&visible[None,:]
        overlaps[:,choose]=pair_iou[:,choose]
        if gt.size(0)>1:
            top,owners=pair_iou.max(1)
            second=pair_iou.topk(2,dim=1).values[:,1]
            competing=torch.where(owners[:,None]==torch.arange(gt.size(0),device=gt.device)[None],
                                  second[:,None],top[:,None])
            competitors[:,choose]=competing[:,choose]
        valid |= choose
    return directions, valid, overlaps, pred_valid, competitors


def rule4_improves(projection, volume_iou, distance, old_projection, old_volume_iou, old_distance, eps=1e-6):
    """Exact improvement predicate from validation preferred_alternative_better."""
    both_zero=(volume_iou<=eps)&(old_volume_iou<=eps)
    better3d=torch.where(both_zero,distance+eps<old_distance,volume_iou>old_volume_iou+eps)
    return (projection>old_projection+eps)&better3d


@torch.no_grad()
def refine_assignment(original, distance, overlap, labels, cfg, logits=None,
                      volume_iou=None, competitor_iou=None):
    """One pass: resolve Rule-4 alternatives from initially unmatched queries.

    Original positives are private keep-options. Displaced positives cannot be
    recycled. Maximize replacement cardinality, then per-GT Rule-4 preference.
    """
    if float(cfg.get('target_margin_iou2d',.05))<0 or float(cfg.get('alternative_max_center',4.))<=0:
        raise ValueError('V3 target margin must be nonnegative and search distance positive')
    indices=original.gt_inds.clone()
    old_queries=torch.nonzero(indices>0,as_tuple=False).flatten()
    stats=dict(refine_eligible_edges=0.,refine_changed=0.,refine_center_gain_sum=0.,
               refine_iou_gain_sum=0.,refine_iou3d_gain_sum=0.,
               refine_zero_iou_center_branch=0.,refine_volume_iou_branch=0.,
               refine_center_worsened=0.)
    for c in range(logits.size(-1) if logits is not None else int(cfg.get('num_classes',10))):
        stats['class_{}_refine_changed'.format(c)]=0.
    if not cfg.get('enable_refinement',True) or not old_queries.numel():
        return original,stats
    if volume_iou is None or competitor_iou is None:
        raise ValueError('Rule-4 refinement requires 3D IoU and same-camera competitor IoU')
    bg=torch.nonzero(indices==0,as_tuple=False).flatten()
    if not bg.numel(): return original,stats
    gt_indices=indices[old_queries]-1
    old_d=distance[old_queries,gt_indices]
    old_o=overlap[old_queries,gt_indices]
    old_v=volume_iou[old_queries,gt_indices]
    d=distance[bg][:,gt_indices];o=overlap[bg][:,gt_indices]
    v=volume_iou[bg][:,gt_indices]
    competing=competitor_iou[bg][:,gt_indices]
    eps=float(cfg.get('geometry_eps',1e-6))
    eligible=(torch.isfinite(d)&torch.isfinite(o)&torch.isfinite(v)&
              (d<float(cfg.get('alternative_max_center',4.)))&(o>eps)&
              (o+eps>=competing+float(cfg.get('target_margin_iou2d',.05)))&
              rule4_improves(o,v,d,old_o[None],old_v[None],old_d[None],eps))
    policy=cfg.get('alternative_class_policy','argmax')
    if policy=='argmax':
        if logits is None: raise ValueError('Same-class alternatives require logits')
        eligible &= logits[bg].argmax(1)[:,None]==labels[gt_indices][None,:]
    elif policy=='compatible':
        if logits is None: raise ValueError('Class gate requires logits')
        z=logits[bg];matched=z[:,labels[gt_indices]]
        eligible &= ((matched.sigmoid()>=float(cfg.get('min_class_score',.02)))&
                     (matched>=z.max(1).values[:,None]-float(cfg.get('class_logit_margin',1.5))))
    elif policy!='all':
        raise ValueError('alternative_class_policy must be argmax, compatible or all')
    stats['refine_eligible_edges']=float(eligible.sum())
    if not eligible.any(): return original,stats
    cost=distance.new_full((distance.size(0),old_queries.numel()),1e9)
    columns=torch.arange(old_queries.numel(),device=distance.device)
    cost[old_queries,columns]=0.
    # Lexicographic per-GT preference matches Rule 4 without its final score
    # tie-break: projected IoU, 3D IoU, then lower center distance. Query index
    # breaks exact geometric ties. Ordinal ranks keep the cardinality bonus bounded.
    host_o,host_v,host_d=o.cpu().tolist(),v.cpu().tolist(),d.cpu().tolist()
    host_eligible,host_bg=eligible.cpu().tolist(),bg.cpu().tolist()
    query_rows,column_ids,cost_values=[],[],[]
    for col in range(old_queries.numel()):
        rows=[r for r in range(len(host_bg)) if host_eligible[r][col]]
        rows.sort(key=lambda r:(-host_o[r][col],-host_v[r][col],host_d[r][col],host_bg[r]))
        for rank,row in enumerate(rows):
            preference=(len(rows)-rank)/(len(rows)+1.)
            query_rows.append(host_bg[row]);column_ids.append(col)
            cost_values.append(-(old_queries.numel()+1+preference))
    cost[torch.tensor(query_rows,device=cost.device),torch.tensor(column_ids,device=cost.device)]=cost.new_tensor(cost_values)
    rows,cols=linear_sum_assignment(cost.cpu().numpy())
    for row,col in zip(rows,cols):
        old=int(old_queries[int(col)]);g=int(gt_indices[int(col)])
        if row==old: continue
        if float(cost[row,col])>=0: raise RuntimeError('Invalid V3 replacement edge')
        indices[old]=0;indices[int(row)]=g+1
        stats['refine_changed']+=1
        stats['class_{}_refine_changed'.format(int(labels[g]))]+=1
        stats['refine_center_gain_sum']+=float(distance[old,g]-distance[row,g])
        stats['refine_iou_gain_sum']+=float(overlap[row,g]-overlap[old,g])
        stats['refine_iou3d_gain_sum']+=float(volume_iou[row,g]-volume_iou[old,g])
        both_zero=bool((volume_iou[row,g]<=eps)&(volume_iou[old,g]<=eps))
        stats['refine_zero_iou_center_branch' if both_zero else 'refine_volume_iou_branch']+=1
        stats['refine_center_worsened']+=float(distance[row,g]>distance[old,g]+eps)
    assigned_labels=torch.full_like(indices,-1)
    positive=indices>0
    assigned_labels[positive]=labels[indices[positive]-1]
    return AssignResult(len(labels),indices,None,labels=assigned_labels),stats


@torch.no_grad()
def negative_categories(overlap, gt_labels, gt_valid, pred_valid, assignment, classes, cfg):
    """Per query/class A/B/C weights; ambiguous geometry gets no extra penalty."""
    weights=overlap.new_zeros((overlap.size(0),classes))
    stats={}
    threshold=float(cfg.get('negative_projection_iou',.01))
    if not 0 < threshold <= 1:
        raise ValueError('negative_projection_iou must be in (0,1]')
    if any(float(cfg.get('negative_'+name+'_weight',1.)) < 0 for name in ('same_class','other_class','background')):
        raise ValueError('V3 negative category weights must be nonnegative')
    background=assignment.gt_inds==0
    any_gt=overlap.max(1).values if overlap.size(1) else overlap.new_zeros(overlap.size(0))
    for c in range(classes):
        own=gt_labels==c
        other=~own
        same=(overlap[:,own].max(1).values if own.any() else torch.zeros_like(any_gt))>=threshold
        different=(overlap[:,other].max(1).values if other.any() else torch.zeros_like(any_gt))>=threshold
        a=background&same&~different
        b=background&different&~same
        # Unknown projection for any annotated GT prevents a confident C label.
        c_mask=background&pred_valid&~same&~different&bool(gt_valid.all())
        masks=(('same_class',a),('other_class',b),('background',c_mask))
        for name,mask in masks:
            weights[mask,c]=float(cfg.get('negative_'+name+'_weight',1.))
            stats['class_{}_negative_{}'.format(c,name)]=float(mask.sum())
        ambiguous=background&~(a|b|c_mask)
        stats['class_{}_negative_ambiguous'.format(c)]=float(ambiguous.sum())
    return weights,stats


def rank_loss(logits, targets, qualities, cfg, negative_weights=None):
    """Return unweighted ranking loss and fixed-schema global diagnostics."""
    # Opt-in assignment-only ranking; defaults preserve V8/V9 exactly.
    positive_mode = cfg.get('ranking_positive_mode', 'quality')
    negative_mode = cfg.get('ranking_negative_mode', 'categorized')
    if positive_mode not in ('quality', 'all_assigned'):
        raise ValueError('ranking_positive_mode must be quality or all_assigned')
    if negative_mode not in ('categorized', 'all_unmatched'):
        raise ValueError('ranking_negative_mode must be categorized or all_unmatched')
    if positive_mode == 'all_assigned':
        qualities = (targets >= 0).to(logits.dtype)
    if negative_mode == 'all_unmatched':
        negative_weights = (targets == -1)[:, None].expand_as(logits).to(logits.dtype)
    if negative_weights is None:
        negative_weights=(targets[:,None]!=torch.arange(logits.size(1),device=targets.device)[None]).to(logits.dtype)
    logits, targets, qualities, negative_weights = gather_rank_batch(
        logits, targets, qualities, bool(cfg.get('cross_gpu', True)),negative_weights)
    zero = logits.sum()*0
    total = zero
    stats = dict(rank_pairs=0., rank_inversions=0., rank_margin_violations=0.,
                 rank_active_classes=0., rank_positive_quality_sum=0.,
                 rank_positive_count=0., rank_selected_negatives=0.)
    temperature = float(cfg.get('temperature', 1.))
    margin = float(cfg.get('margin', .5))
    maximum = int(cfg.get('hard_negative_max', 64))
    mode=cfg.get('ranking_mode','pairwise')
    if temperature <= 0 or maximum < 0:
        raise ValueError('V3 temperature must be positive and hard_negative_max nonnegative')
    if mode not in ('pairwise','listwise'):
        raise ValueError('ranking_mode must be pairwise or listwise')
    for c in range(logits.size(1)):
        positive = targets == c
        if positive_mode == 'quality':
            positive = positive & (qualities > float(cfg.get('min_rank_quality', .01)))
        negative = (targets != c)&(negative_weights[:,c]>0)
        pos, q = logits[positive, c], qualities[positive].detach()
        neg = logits[negative, c]
        nw=negative_weights[negative,c].detach()
        if maximum and neg.numel() > maximum:
            # Selection is discrete; gradients flow to the selected logits.
            neg,selected = neg.topk(maximum)
            nw=nw[selected]
        pairs = pos.numel()*neg.numel()
        stats['class_{}_rank_positives'.format(c)] = float(pos.numel())
        stats['class_{}_rank_negatives'.format(c)] = float(neg.numel())
        if not pairs:
            continue
        if mode=='listwise':
            # One positive competes against the entire eligible negative set.
            # Factorization avoids allocating a P x N tensor when K=0.
            negative_log_mass=torch.logsumexp(neg/temperature+nw.log(),dim=0)
            total=total+(q*F.softplus(margin/temperature+negative_log_mass-pos/temperature)).mean()
        else:
            difference = neg[None, :]-pos[:, None]
            total = total + (q[:, None]*nw[None,:]*F.softplus((margin+difference)/temperature)).mean()
        stats['rank_pairs'] += pairs
        # Exact comparison counts without a potentially large P x N matrix.
        sorted_neg=neg.detach().sort().values
        stats['rank_inversions'] += float((neg.numel()-torch.searchsorted(
            sorted_neg,pos.detach().contiguous(),right=True)).sum())
        stats['rank_margin_violations'] += float((neg.numel()-torch.searchsorted(
            sorted_neg,(pos.detach()-margin).contiguous(),right=True)).sum())
        stats['rank_active_classes'] += 1
        stats['rank_positive_quality_sum'] += float(q.sum())
        stats['rank_positive_count'] += pos.numel()
        stats['rank_selected_negatives'] += neg.numel()
    return total/max(1., stats['rank_active_classes']), stats


def layer_losses(logits, encoded, gt_boxes, gt_labels, metas, assigner, cfg):
    """Refine HM once, then share final targets across every supervision term."""
    sigma_r = float(cfg.get('sigma_radial', 2.))
    sigma_t = float(cfg.get('sigma_tangential', 1.))
    alpha_r = float(cfg.get('alpha_radial', 1.))
    alpha_t = float(cfg.get('alpha_tangential', 1.))
    if min(sigma_r, sigma_t) <= 0 or min(alpha_r, alpha_t) < 0:
        raise ValueError('V3 scales must be positive and alpha weights nonnegative')
    targets = torch.full(logits.shape[:2], -1, device=logits.device, dtype=torch.long)
    quality = logits.new_zeros(logits.shape[:2])
    negative_weights=torch.zeros_like(logits)
    ray_sum = encoded.sum()*0
    results = []
    stats = {name: 0. for name in ('hm_positive', 'hm_background', 'ray_valid',
             'ray_missing_view', 'radial_abs_sum', 'tangential_abs_sum',
             'quality_sum', 'radial_penalty_sum', 'tangential_penalty_sum')}
    for name in ('refine_eligible_edges','refine_changed','refine_center_gain_sum','refine_iou_gain_sum',
                 'refine_iou3d_gain_sum','refine_zero_iou_center_branch',
                 'refine_volume_iou_branch','refine_center_worsened'):
        stats[name]=0.
    for c in range(logits.size(-1)):
        stats['class_{}_hm_positive'.format(c)] = 0.
        stats['class_{}_refine_changed'.format(c)] = 0.
        for category in ('same_class','other_class','background','ambiguous'):
            stats['class_{}_negative_{}'.format(c,category)]=0.
    for b, (boxes, labels, meta) in enumerate(zip(gt_boxes, gt_labels, metas)):
        with torch.no_grad():
            original = assigner.assign(encoded[b].detach(), logits[b].detach(), boxes, labels)
            prediction=denormalize_bbox(encoded[b].detach(),None)
            direction,valid,overlap,pred_valid,competitor_iou=frame_geometry(prediction,boxes,meta)
            distance=torch.linalg.vector_norm(prediction[:,None,:2]-boxes[None,:,:2],dim=-1)
            volume_iou=iou3d(prediction,boxes) if cfg.get('enable_refinement',True) else None
            assignment,refinement_stats=refine_assignment(original,distance,overlap,labels,cfg,
                logits[b].detach(),volume_iou,competitor_iou)
            negative_weights[b],category_stats=negative_categories(
                overlap,labels,valid,pred_valid,assignment,logits.size(-1),cfg)
            for key,value in dict(refinement_stats,**category_stats).items():
                stats[key]+=value
        results.append(assignment)
        positives = torch.nonzero(assignment.gt_inds > 0, as_tuple=False).flatten()
        stats['hm_positive'] += positives.numel()
        stats['hm_background'] += int((assignment.gt_inds == 0).sum())
        if not positives.numel():
            continue
        indices = assignment.gt_inds[positives]-1
        targets[b, positives] = labels[indices]
        for c in range(logits.size(-1)):
            stats['class_{}_hm_positive'.format(c)] += int((labels[indices] == c).sum())
        keep = valid[indices]
        stats['ray_missing_view'] += int((~keep).sum())
        qidx, gidx = positives[keep], indices[keep]
        if not qidx.numel():
            continue
        # PETR encodes physical x/y centers in channels 0 and 1.
        delta = encoded[b, qidx, :2]-boxes[gidx, :2]
        u = direction[gidx]
        radial = (delta*u).sum(-1)
        tangent = delta[:, 0]*(-u[:, 1])+delta[:, 1]*u[:, 0]
        rloss = F.smooth_l1_loss(radial/sigma_r, torch.zeros_like(radial), reduction='sum')
        tloss = F.smooth_l1_loss(tangent/sigma_t, torch.zeros_like(tangent), reduction='sum')
        ray_sum = ray_sum + alpha_r*rloss + alpha_t*tloss
        q = torch.exp(-((radial.detach()/sigma_r)**2+(tangent.detach()/sigma_t)**2))
        quality[b, qidx] = q
        stats['ray_valid'] += qidx.numel()
        stats['radial_abs_sum'] += float(radial.detach().abs().sum())
        stats['tangential_abs_sum'] += float(tangent.detach().abs().sum())
        stats['radial_penalty_sum'] += float(rloss.detach())
        stats['tangential_penalty_sum'] += float(tloss.detach())
        stats['quality_sum'] += float(q.sum())
    count = encoded.new_tensor(stats['ray_valid'])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(count)
        count = count/dist.get_world_size()
    ray = ray_sum/count.clamp(min=1.)
    if not cfg.get('enable_ray', True):
        ray = encoded.sum()*0
    # Always return the same ranking diagnostic keys, including when disabled.
    ranking_cfg = dict(cfg)
    if cfg.get('enable_ranking', True):
        ranking, rank_stats = rank_loss(logits.flatten(0, 1), targets.flatten(), quality.flatten(), ranking_cfg,
                                        negative_weights.flatten(0,1))
    else:
        ranking_cfg['cross_gpu'] = False
        with torch.no_grad():
            _, rank_stats = rank_loss(logits.detach().flatten(0, 1),
                                      targets.flatten(), quality.flatten()*0, ranking_cfg,
                                      negative_weights.flatten(0,1))
        ranking = logits.sum()*0
    stats.update(rank_stats)
    return results, ray, ranking, stats
