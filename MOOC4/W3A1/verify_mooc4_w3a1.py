import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Autonomous_driving_application_Car_detection.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex1 yolo_filter_boxes
    ('Ex1 box_scores = confidence*probs',   "box_scores = box_confidence * box_class_probs"),
    ('Ex1 argmax for classes',              "box_classes = tf.math.argmax(box_scores, axis=-1)"),
    ('Ex1 reduce_max for scores',           "box_class_scores = tf.math.reduce_max(box_scores, axis=-1)"),
    ('Ex1 threshold mask',                  "filtering_mask = box_class_scores >= threshold"),
    ('Ex1 boolean_mask scores',             "scores = tf.boolean_mask(box_class_scores, filtering_mask)"),
    ('Ex1 boolean_mask boxes',              "boxes = tf.boolean_mask(boxes, filtering_mask)"),
    ('Ex1 boolean_mask classes',            "classes = tf.boolean_mask(box_classes, filtering_mask)"),
    # Ex2 iou
    ('Ex2 xi1 max',                         "xi1 = max(box1_x1, box2_x1)"),
    ('Ex2 yi1 max',                         "yi1 = max(box1_y1, box2_y1)"),
    ('Ex2 xi2 min',                         "xi2 = min(box1_x2, box2_x2)"),
    ('Ex2 yi2 min',                         "yi2 = min(box1_y2, box2_y2)"),
    ('Ex2 inter_area',                      "inter_area = inter_width * inter_height"),
    ('Ex2 union_area',                      "union_area = box1_area + box2_area - inter_area"),
    ('Ex2 iou = inter/union',              "iou = inter_area / union_area"),
    # Ex3 yolo_non_max_suppression
    ('Ex3 boolean_mask boxes_label',        "boxes_label = tf.boolean_mask(boxes, filtering_mask)"),
    ('Ex3 boolean_mask scores_label',       "scores_label = tf.boolean_mask(scores, filtering_mask)"),
    ('Ex3 non_max_suppression call',        "nms_indices_label = tf.image.non_max_suppression("),
    ('Ex3 gather selected_indices',         "nms_indices.append(tf.gather(selected_indices, nms_indices_label))"),
    ('Ex3 tf.concat nms_indices',           "nms_indices = tf.concat(nms_indices, axis=0)"),
    ('Ex3 gather scores',                   "scores = tf.gather(scores, nms_indices)"),
    ('Ex3 gather boxes',                    "boxes = tf.gather(boxes, nms_indices)"),
    ('Ex3 gather classes',                  "classes = tf.gather(classes, nms_indices)"),
    # Ex4 yolo_eval
    ('Ex4 unpack yolo_outputs',             "box_xy, box_wh, box_confidence, box_class_probs = yolo_outputs"),
    ('Ex4 boxes_to_corners',                "boxes = yolo_boxes_to_corners(box_xy, box_wh)"),
    ('Ex4 yolo_filter_boxes call',          "scores, boxes, classes = yolo_filter_boxes(boxes,"),
    ('Ex4 scale_boxes',                     "boxes = scale_boxes(boxes, image_shape)"),
    ('Ex4 yolo_non_max_suppression call',   "scores, boxes, classes = yolo_non_max_suppression(scores,"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
