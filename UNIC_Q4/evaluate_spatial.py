"""Actual-count pilot evaluator: top-confidence query against MOS-ranked crops."""
import math
from collections import defaultdict

import torch
from . import path_setup  # noqa: F401
from util.box_ops import box_cxcywh_to_xyxy, box_iou


def score_record(prediction, target):
    """Deterministic ties: query index, then annotation ID, both ascending."""
    logits, boxes = prediction['pred_logits'], prediction['pred_boxes']
    if not torch.isfinite(logits).all() or not torch.isfinite(boxes).all():
        raise ValueError('Nonfinite prediction')
    if len(target['boxes']) < 10 or not torch.isfinite(target['boxes']).all():
        raise ValueError('Missing/nonfinite reference crops')
    query = int(logits[:, 0].argmax())
    pred = box_cxcywh_to_xyxy(boxes[query:query+1])
    references = box_cxcywh_to_xyxy(target['boxes'])
    if (pred[:, 2:] <= pred[:, :2]).any() or (references[:, 2:] <= references[:, :2]).any():
        raise ValueError('Degenerate predicted/reference box')
    ids = target['annotation_ids'].tolist()
    scores = target['scores'].tolist()
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    overlap = box_iou(pred, references[order[:10]])[0][0]
    best5, best10, best1 = float(overlap[:5].max()), float(overlap.max()), float(overlap[0])
    row = dict(source_id=int(target['image_id'][0]), view_id=int(target['view_id']),
        predicted_box_cxcywh=boxes[query].tolist(), predicted_score=float(logits[query,0].sigmoid()),
        query_id=query, reference_ids=[ids[i] for i in order[:10]],
        iou_top5=best5, iou_best=best1,
        mos_ties=len(set(scores)) < len(scores),
        query_ties=int((logits[:,0] == logits[query,0]).sum()) > 1)
    for k, value in ((5, best5), (10, best10)):
        for threshold in (.85, .90):
            row[f'acc1_{k}@{threshold:.2f}'] = int(value > threshold)
    return row


def aggregate(records, expected):
    actual = [(r['source_id'], r['view_id']) for r in records]
    if len(actual) != len(set(actual)) or set(actual) != set(expected) or len(expected) != len(set(expected)):
        raise ValueError('Missing, duplicate or unexpected evaluation view IDs')
    keys = ('iou_top5','iou_best','acc1_5@0.85','acc1_5@0.90','acc1_10@0.85','acc1_10@0.90')
    grouped = defaultdict(list)
    for row in records:
        if any(not math.isfinite(row[key]) for key in keys):
            raise ValueError('Invalid metric record')
        grouped[row['source_id']].append(row)
    if not grouped:
        raise ValueError('Empty evaluation')
    # Each source gets equal weight; average its multiple initial views first.
    result = {key: sum(sum(r[key] for r in rows)/len(rows) for rows in grouped.values())/len(grouped)
              for key in keys}
    result.update(source_count=len(grouped), view_count=len(records),
                  estimand='equal source mean of per-source mean over all locked development views')
    return result
