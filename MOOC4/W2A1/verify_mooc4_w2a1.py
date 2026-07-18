import json, sys
sys.stdout.reconfigure(encoding='utf-8')

def verify(filepath, label):
    with open(filepath, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

    checks = [
        # Ex1 identity_block
        ('Ex1 2nd Conv2D same',         "Conv2D(filters = F2, kernel_size = f, strides = (1,1), padding = 'same'"),
        ('Ex1 2nd BatchNorm',           "BatchNormalization(axis = 3)(X)"),
        ('Ex1 2nd ReLU',                "Activation('relu')(X)"),
        ('Ex1 3rd Conv2D valid',        "Conv2D(filters = F3, kernel_size = 1, strides = (1,1), padding = 'valid'"),
        ('Ex1 3rd BatchNorm (no ReLU)', "BatchNormalization(axis = 3)(X)"),
        ('Ex1 Add + shortcut',          "Add()([X, X_shortcut])"),
        ('Ex1 final ReLU',              "Activation('relu')(X)"),
        # Ex2 convolutional_block
        ('Ex2 2nd Conv2D same',         "Conv2D(filters = F2, kernel_size = f, strides = (1,1), padding = 'same'"),
        ('Ex2 3rd Conv2D valid',        "Conv2D(filters = F3, kernel_size = 1, strides = (1,1), padding = 'valid'"),
        ('Ex2 shortcut Conv2D',         "Conv2D(filters = F3, kernel_size = 1, strides = (s,s), padding = 'valid'"),
        ('Ex2 shortcut BatchNorm',      "BatchNormalization(axis = 3)(X_shortcut)"),
        ('Ex2 Add([X, X_shortcut])',    "Add()([X, X_shortcut])"),
        # Ex3 ResNet50
        ('Ex3 Stage3 conv block',       "convolutional_block(X, f = 3, filters = [128, 128, 512], s = 2)"),
        ('Ex3 Stage3 id block x3',      "identity_block(X, 3, [128, 128, 512])"),
        ('Ex3 Stage4 conv block',       "convolutional_block(X, f = 3, filters = [256, 256, 1024], s = 2)"),
        ('Ex3 Stage4 id block x5',      "identity_block(X, 3, [256, 256, 1024])"),
        ('Ex3 Stage5 conv block',       "convolutional_block(X, f = 3, filters = [512, 512, 2048], s = 2)"),
        ('Ex3 Stage5 id block x2',      "identity_block(X, 3, [512, 512, 2048])"),
        ('Ex3 AvgPool',                 "AveragePooling2D(pool_size=(2, 2))(X)"),
    ]
    all_ok = True
    print(f"\n=== {label} ===")
    for name, snippet in checks:
        found = snippet in src
        status = 'OK' if found else 'MISS'
        print(f'  [{status}] {name}')
        if not found:
            all_ok = False
    print(f'=> All passed: {all_ok}')
    return all_ok

ok1 = verify('Residual_Networks.ipynb', 'Residual_Networks.ipynb')
ok2 = verify('.ipynb_checkpoints/Residual_Networks-checkpoint.ipynb', 'Checkpoint')
print(f'\n=== FINAL: Both files OK: {ok1 and ok2} ===')
