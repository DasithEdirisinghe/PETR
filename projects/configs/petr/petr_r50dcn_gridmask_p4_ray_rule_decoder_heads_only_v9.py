"""V9: original HM positives with V8 ray and listwise ranking supervision.

Base: V8, original PETR-R50 epoch-24 checkpoint, decoder/head-only.
Compared with V8: disable alternative search and assignment swapping only.
All losses use original HM targets at each decoder layer. Keep loss weights,
quality weighting, negative eligibility, cross-GPU ranking, optimizer, freeze
policy, seed (launcher), and global batch size 8 unchanged. One epoch.
Refinement diagnostics must remain zero. AP improvement is experimental.
"""
_base_ = ['./petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v8.py']

model = dict(pts_bbox_head=dict(rule_v3_cfg=dict(enable_refinement=False)))
total_epochs = 1
runner = dict(max_epochs=total_epochs)
evaluation = dict(interval=1)
work_dir = 'results/petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v9'
