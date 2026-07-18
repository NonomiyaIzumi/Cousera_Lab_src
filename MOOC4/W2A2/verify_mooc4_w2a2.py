import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Transfer_learning_with_MobileNet_v1.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex1 data_augmenter
    ('Ex1 Sequential model',        "data_augmentation = tf.keras.Sequential()"),
    ('Ex1 RandomFlip horizontal',   "data_augmentation.add(RandomFlip('horizontal'))"),
    ('Ex1 RandomRotation 0.2',      "data_augmentation.add(RandomRotation(0.2))"),
    # Ex2 alpaca_model
    ('Ex2 include_top=False',       "include_top=False"),
    ('Ex2 base frozen',             "base_model.trainable = False"),
    ('Ex2 input shape',             "inputs = tf.keras.Input(shape=input_shape)"),
    ('Ex2 data augmentation call',  "x = data_augmentation(inputs)"),
    ('Ex2 preprocess_input',        "x = preprocess_input(x)"),
    ('Ex2 base_model call train=F', "x = base_model(x, training=False)"),
    ('Ex2 GlobalAvgPool',           "x = tfl.GlobalAveragePooling2D()(x)"),
    ('Ex2 Dropout 0.2',             "x = tfl.Dropout(0.2)(x)"),
    ('Ex2 Dense 1 output',          "outputs = tfl.Dense(1)(x)"),
    ('Ex2 Model creation',          "model = tf.keras.Model(inputs, outputs)"),
    # Ex3 fine-tuning
    ('Ex3 freeze layers',           "layer.trainable = False"),
    ('Ex3 BinaryCrossentropy',      "tf.keras.losses.BinaryCrossentropy(from_logits=True)"),
    ('Ex3 Adam 0.1*lr',             "tf.keras.optimizers.Adam(lr=0.1 * base_learning_rate)"),
    ('Ex3 metrics accuracy',        "metrics = ['accuracy']"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
