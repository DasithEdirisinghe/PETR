"""V11: assignment-only ranking; all positives versus all unmatched queries.

Compared with V9: ranking uses unit positive quality, no ray-validity or
quality eligibility filter, and every unmatched query as a unit-weight negative
for each class. Matched queries are never extra ranking negatives. Assignment,
ray/box/cls supervision, weights, optimizer and freeze policy remain inherited.
One epoch from original epoch 24; separate output directory.
"""
_base_ = ['./petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v9.py']
model = dict(pts_bbox_head=dict(rule_v3_cfg=dict(
    ranking_positive_mode='all_assigned',
    ranking_negative_mode='all_unmatched')))
total_epochs = 1
runner = dict(max_epochs=total_epochs)
evaluation = dict(interval=1)
work_dir = 'results/petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v11'
