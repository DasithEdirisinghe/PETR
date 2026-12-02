"""V14: fresh 24-epoch PETR-R50 training with V12 supervision.

Base: normal fresh 2-GPU/global-batch-8 PETR recipe. No detector checkpoint
or optimizer resume. Retains pretrained ResNet-50 initialization and baseline
BN freezing. Backbone, neck, positional modules, decoder, queries and heads
follow baseline trainability; no decoder-only freeze policy is inherited.
Supervision matches V10/V12 exactly: original HM plus Rule-4 refinement shared
by standard cls/box losses, ray regression, and all-assigned/all-unmatched
class-wise cross-GPU listwise ranking at every decoder layer. Enabled from
initialization, without an additional warm-up or altered matching schedule.
Compared with V12: fresh detector, full-model training, 24 planned epochs,
base LR 2e-4 (baseline backbone multiplier 0.1), global batch 8.
"""
_base_ = './petr_r50dcn_gridmask_p4_nuscenes_fresh_2gpu_global_batch8.py'

model = dict(parameter_freeze_cfg=None, pts_bbox_head=dict(rule_v3_cfg=dict(
    enable_refinement=True,
    ranking_positive_mode='all_assigned',
    ranking_negative_mode='all_unmatched',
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


custom_imports = dict(
    imports=['projects.mmdet3d_plugin.hooks.ray_rule_diagnostics'],
    allow_failed_imports=False)
custom_hooks = [dict(type='RuleV3DiagnosticsHook', grad_interval=50)]
load_from = None
resume_from = None
optimizer = dict(lr=2e-4)
total_epochs = 24
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
evaluation = dict(interval=1)
checkpoint_config = dict(interval=1, max_keep_ckpts=24)
work_dir = 'results/petr_r50dcn_gridmask_p4_ray_rule_full_train_v14'
