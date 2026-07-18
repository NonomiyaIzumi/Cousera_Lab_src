import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Image_segmentation_Unet_v2.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex1 conv_block
    ('Ex1 Conv2D 1st, n_filters, kernel=3',     "Conv2D(n_filters,   # Number of filters\n                  3,           # Kernel size   \n                  activation='relu',\n                  padding='same',\n                  kernel_initializer='he_normal')(inputs)"),
    ('Ex1 Conv2D 2nd, n_filters, kernel=3',     "Conv2D(n_filters,   # Number of filters\n                  3,           # Kernel size\n                  activation='relu',\n                  padding='same',\n                  kernel_initializer='he_normal')(conv)"),
    ('Ex1 Dropout conditional',                 "conv = Dropout(dropout_prob)(conv)"),
    ('Ex1 MaxPooling2D 2x2',                    "next_layer = MaxPooling2D(pool_size=(2, 2))(conv)"),
    # Ex2 upsampling_block
    ('Ex2 Conv2DTranspose n_filters, 3, s=2',   "Conv2DTranspose(\n                 n_filters,    # number of filters\n                 3,            # Kernel size\n                 strides=(2, 2),\n                 padding='same')(expansive_input)"),
    ('Ex2 concatenate [up, contractive]',        "merge = concatenate([up, contractive_input], axis=3)"),
    ('Ex2 Conv2D 1st after concat',             "Conv2D(n_filters,   # Number of filters\n                 3,            # Kernel size\n                 activation='relu',\n                 padding='same',\n                 kernel_initializer='he_normal')(merge)"),
    ('Ex2 Conv2D 2nd after concat',             "Conv2D(n_filters,   # Number of filters\n                 3,            # Kernel size\n                 activation='relu',\n                 padding='same',\n                 kernel_initializer='he_normal')(conv)"),
    # Ex3 unet_model - encoder
    ('Ex3 cblock1 n_filters',                   "cblock1 = conv_block(inputs, n_filters)"),
    ('Ex3 cblock2 n_filters*2',                 "cblock2 = conv_block(cblock1[0], n_filters * 2)"),
    ('Ex3 cblock3 n_filters*4',                 "cblock3 = conv_block(cblock2[0], n_filters * 4)"),
    ('Ex3 cblock4 dropout=0.3',                 "cblock4 = conv_block(cblock3[0], n_filters * 8, dropout_prob=0.3)"),
    ('Ex3 cblock5 dropout no maxpool',          "cblock5 = conv_block(cblock4[0], n_filters * 16, dropout_prob=0.3, max_pooling=False)"),
    # Ex3 unet_model - decoder
    ('Ex3 ublock6 cblock5[0], cblock4[1]',      "ublock6 = upsampling_block(cblock5[0], cblock4[1],  n_filters * 8)"),
    ('Ex3 ublock7 cblock3[1]',                  "ublock7 = upsampling_block(ublock6, cblock3[1],  n_filters * 4)"),
    ('Ex3 ublock8 cblock2[1]',                  "ublock8 = upsampling_block(ublock7, cblock2[1],  n_filters * 2)"),
    ('Ex3 ublock9 cblock1[1]',                  "ublock9 = upsampling_block(ublock8, cblock1[1],  n_filters)"),
    # Ex3 final conv
    ('Ex3 conv10 n_classes, kernel=1',          "conv10 = Conv2D(n_classes, 1, padding='same')(conv9)"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
