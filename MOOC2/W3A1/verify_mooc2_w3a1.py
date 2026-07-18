import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Tensorflow_introduction.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    ('Ex1 linear X',        'tf.constant(np.random.randn(3, 1), name="X")'),
    ('Ex1 linear Y=WX+b',   'tf.add(tf.matmul(W, X), b)'),
    ('Ex2 sigmoid cast',    'tf.cast(z, tf.float32)'),
    ('Ex2 sigmoid keras',   'tf.keras.activations.sigmoid(z)'),
    ('Ex3 one_hot',         'tf.reshape(tf.one_hot(label, C, axis=0), shape=[C, ])'),
    ('Ex4 W1 Variable',     'tf.Variable(initializer(shape=(25, 12288)))'),
    ('Ex4 b1 Variable',     'tf.Variable(initializer(shape=(25, 1)))'),
    ('Ex4 W3 Variable',     'tf.Variable(initializer(shape=(6, 12)))'),
    ('Ex5 Z1 matmul',       'tf.math.add(tf.linalg.matmul(W1, X), b1)'),
    ('Ex5 A1 relu',         'tf.keras.activations.relu(Z1)'),
    ('Ex5 Z3 last layer',   'tf.math.add(tf.linalg.matmul(W3, A2), b3)'),
    ('Ex6 cross entropy',   'tf.keras.losses.categorical_crossentropy'),
    ('Ex6 from_logits',     'from_logits=True'),
    ('Ex6 reduce_sum',      'tf.reduce_sum'),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
