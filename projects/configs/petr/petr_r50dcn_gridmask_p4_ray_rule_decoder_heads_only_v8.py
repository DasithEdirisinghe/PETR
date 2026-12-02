"""V8: revised Rule V3, conservative HM refinement plus ray/batch supervision.

Base: V3 no-rule, one-epoch decoder/head-only control, original epoch 24.
Compared with V6: share one final assignment across all losses, add ray
regression, categorized negatives and full-batch quality-weighted ranking.
Compared with V7: use validation Rule-4 eligibility relative to HM: target
projection ownership margin, higher 2D IoU, and higher 3D IoU (center fallback
only when both 3D IoUs are zero). Conflicts are solved jointly; displaced
queries are not recycled. Confidence is excluded from alternative selection.
Ranking uses all eligible negatives with a listwise log-sum-exp objective;
the earlier pairwise objective remains selectable for ablation.
Supersedes the initial fixed-HM V8 draft, held before training. V1/V2 disabled.
Weights are pilot settings, not established optima. See RULE_V3_HM_RAY_RANKING_DESIGN.md.
"""
_base_ = ['./petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v3.py']

model = dict(pts_bbox_head=dict(rule_v3_cfg=dict(
    enable_refinement=True,
    target_margin_iou2d=0.05,
    alternative_max_center=4.0,
    geometry_eps=1e-6,
    alternative_class_policy='argmax',
    negative_projection_iou=0.01,
    negative_same_class_weight=1.0,
    negative_other_class_weight=1.0,
    negative_background_weight=1.0,
    enable_ray=True,
    enable_ranking=True,
    cross_gpu=True,
    sigma_radial=2.0,
    sigma_tangential=1.0,
    alpha_radial=1.0,
    alpha_tangential=1.0,
    min_rank_quality=0.01,
    ranking_mode='listwise',
    hard_negative_max=0,
    margin=0.5,
    temperature=1.0,
    ray_weight=0.05,
    rank_weight=0.05)))

custom_hooks = [dict(type='RuleV3DiagnosticsHook',grad_interval=50)]
total_epochs = 1
runner = dict(max_epochs=total_epochs)
evaluation = dict(interval=1)
work_dir = 'results/petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v8'
