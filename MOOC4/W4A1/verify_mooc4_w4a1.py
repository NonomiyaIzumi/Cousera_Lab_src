import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Face_Recognition.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex1 triplet_loss
    ('Ex1 pos_dist tf.reduce_sum tf.square',    "pos_dist = tf.reduce_sum(tf.square(tf.subtract(anchor, positive)), axis=-1)"),
    ('Ex1 neg_dist tf.reduce_sum tf.square',    "neg_dist = tf.reduce_sum(tf.square(tf.subtract(anchor, negative)), axis=-1)"),
    ('Ex1 basic_loss pos-neg+alpha',            "basic_loss = tf.add(tf.subtract(pos_dist, neg_dist), alpha)"),
    ('Ex1 loss max+sum',                        "loss = tf.reduce_sum(tf.maximum(basic_loss, 0.0))"),
    # Ex2 verify
    ('Ex2 img_to_encoding',                     "encoding = img_to_encoding(image_path, model)"),
    ('Ex2 np.linalg.norm dist',                 "dist = np.linalg.norm(encoding - database[identity])"),
    ('Ex2 if dist < 0.7 open',                  "if dist < 0.7:"),
    ('Ex2 door_open = True',                    "door_open = True"),
    ('Ex2 door_open = False',                   "door_open = False"),
    ('Ex2 return dist, door_open',              "return dist, door_open"),
    # Ex3 who_is_it
    ('Ex3 img_to_encoding',                     "encoding = img_to_encoding(image_path, model)"),
    ('Ex3 min_dist = 100',                      "min_dist = 100"),
    ('Ex3 loop database.items()',               "for (name, db_enc) in database.items():"),
    ('Ex3 dist np.linalg.norm',                 "dist = np.linalg.norm(encoding - db_enc)"),
    ('Ex3 if dist < min_dist',                  "if dist < min_dist:"),
    ('Ex3 min_dist = dist',                     "min_dist = dist"),
    ('Ex3 identity = name',                     "identity = name"),
    ('Ex3 return min_dist, identity',           "return min_dist, identity"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
