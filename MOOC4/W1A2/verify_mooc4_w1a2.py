import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Convolution_model_Application.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex1 happyModel - Sequential
    ('Ex1 ZeroPadding2D pad=3',     "tfl.ZeroPadding2D(padding=3, input_shape=(64, 64, 3))"),
    ('Ex1 Conv2D 32 7x7',           "tfl.Conv2D(filters=32, kernel_size=(7, 7), strides=(1, 1))"),
    ('Ex1 BatchNormalization axis3',"tfl.BatchNormalization(axis=3)"),
    ('Ex1 ReLU',                    "tfl.ReLU()"),
    ('Ex1 MaxPool2D',               "tfl.MaxPool2D()"),
    ('Ex1 Flatten',                 "tfl.Flatten()"),
    ('Ex1 Dense sigmoid',           "tfl.Dense(units=1, activation='sigmoid')"),
    # Ex2 convolutional_model - Functional
    ('Ex2 Conv2D 8 4x4 same',       "tfl.Conv2D(filters=8, kernel_size=(4, 4), strides=(1, 1), padding='same')(input_img)"),
    ('Ex2 ReLU A1',                 "tfl.ReLU()(Z1)"),
    ('Ex2 MaxPool 8x8 stride8',     "tfl.MaxPool2D(pool_size=(8, 8), strides=(8, 8), padding='same')(A1)"),
    ('Ex2 Conv2D 16 2x2 same',      "tfl.Conv2D(filters=16, kernel_size=(2, 2), strides=(1, 1), padding='same')(P1)"),
    ('Ex2 MaxPool 4x4 stride4',     "tfl.MaxPool2D(pool_size=(4, 4), strides=(4, 4), padding='same')(A2)"),
    ('Ex2 Flatten F',               "tfl.Flatten()(P2)"),
    ('Ex2 Dense 6 softmax',         "tfl.Dense(units=6, activation='softmax')(F)"),
    ('Ex2 Model creation',          "tf.keras.Model(inputs=input_img, outputs=outputs)"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
