import json

nb_path = r"e:\SU26\DPL302m\Cousera\MOOC4\W2A1\Residual_Networks.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

solutions = {

"# GRADED FUNCTION: identity_block": [
"# UNQ_C1\n",
"# GRADED FUNCTION: identity_block\n",
"\n",
"def identity_block(X, f, filters, initializer=random_uniform):\n",
"    \"\"\"\n",
"    Implementation of the identity block as defined in Figure 4\n",
"    Arguments: X, f, filters, initializer\n",
"    Returns: X -- output of the identity block\n",
"    \"\"\"\n",
"    F1, F2, F3 = filters\n",
"    X_shortcut = X\n",
"    \n",
"    # First component of main path\n",
"    X = Conv2D(filters = F1, kernel_size = 1, strides = (1,1), padding = 'valid', kernel_initializer = initializer(seed=0))(X)\n",
"    X = BatchNormalization(axis = 3)(X)\n",
"    X = Activation('relu')(X)\n",
"    \n",
"    ### START CODE HERE\n",
"    ## Second component of main path (\u22483 lines)\n",
"    ## Set the padding = 'same'\n",
"    X = Conv2D(filters = F2, kernel_size = f, strides = (1,1), padding = 'same', kernel_initializer = initializer(seed=0))(X)\n",
"    X = BatchNormalization(axis = 3)(X)\n",
"    X = Activation('relu')(X)\n",
"\n",
"    ## Third component of main path (\u22482 lines)\n",
"    ## Set the padding = 'valid'\n",
"    X = Conv2D(filters = F3, kernel_size = 1, strides = (1,1), padding = 'valid', kernel_initializer = initializer(seed=0))(X)\n",
"    X = BatchNormalization(axis = 3)(X)\n",
"    \n",
"    ## Final step: Add shortcut value to main path, and pass it through a RELU activation (\u22482 lines)\n",
"    X = Add()([X, X_shortcut])\n",
"    X = Activation('relu')(X)\n",
"    ### END CODE HERE\n",
"\n",
"    return X"
],

"# GRADED FUNCTION: convolutional_block": [
"# UNQ_C2\n",
"# GRADED FUNCTION: convolutional_block\n",
"\n",
"def convolutional_block(X, f, filters, s = 2, initializer=glorot_uniform):\n",
"    \"\"\"\n",
"    Implementation of the convolutional block as defined in Figure 4\n",
"    Arguments: X, f, filters, s, initializer\n",
"    Returns: X -- output of the convolutional block\n",
"    \"\"\"\n",
"    F1, F2, F3 = filters\n",
"    X_shortcut = X\n",
"\n",
"    ##### MAIN PATH #####\n",
"    \n",
"    # First component of main path glorot_uniform(seed=0)\n",
"    X = Conv2D(filters = F1, kernel_size = 1, strides = (s, s), padding='valid', kernel_initializer = initializer(seed=0))(X)\n",
"    X = BatchNormalization(axis = 3)(X)\n",
"    X = Activation('relu')(X)\n",
"\n",
"    ### START CODE HERE\n",
"    \n",
"    ## Second component of main path (\u22483 lines)\n",
"    X = Conv2D(filters = F2, kernel_size = f, strides = (1,1), padding = 'same', kernel_initializer = initializer(seed=0))(X)\n",
"    X = BatchNormalization(axis = 3)(X)\n",
"    X = Activation('relu')(X)\n",
"\n",
"    ## Third component of main path (\u22482 lines)\n",
"    X = Conv2D(filters = F3, kernel_size = 1, strides = (1,1), padding = 'valid', kernel_initializer = initializer(seed=0))(X)\n",
"    X = BatchNormalization(axis = 3)(X)\n",
"    \n",
"    ##### SHORTCUT PATH ##### (\u22482 lines)\n",
"    X_shortcut = Conv2D(filters = F3, kernel_size = 1, strides = (s,s), padding = 'valid', kernel_initializer = initializer(seed=0))(X_shortcut)\n",
"    X_shortcut = BatchNormalization(axis = 3)(X_shortcut)\n",
"    \n",
"    ### END CODE HERE\n",
"\n",
"    # Final step: Add shortcut value to main path (Use this order [X, X_shortcut]), and pass it through a RELU activation\n",
"    X = Add()([X, X_shortcut])\n",
"    X = Activation('relu')(X)\n",
"    \n",
"    return X\n",
"    "
],

"# GRADED FUNCTION: ResNet50": [
"# UNQ_C3\n",
"# GRADED FUNCTION: ResNet50\n",
"\n",
"def ResNet50(input_shape = (64, 64, 3), classes = 6, training=False):\n",
"    \"\"\"\n",
"    Stage-wise implementation of ResNet50.\n",
"    Returns: model -- a Model() instance in Keras\n",
"    \"\"\"\n",
"    X_input = Input(input_shape)\n",
"    X = ZeroPadding2D((3, 3))(X_input)\n",
"    \n",
"    # Stage 1\n",
"    X = Conv2D(64, (7, 7), strides = (2, 2), kernel_initializer = glorot_uniform(seed=0))(X)\n",
"    X = BatchNormalization(axis = 3)(X)\n",
"    X = Activation('relu')(X)\n",
"    X = MaxPooling2D((3, 3), strides=(2, 2))(X)\n",
"\n",
"    # Stage 2\n",
"    X = convolutional_block(X, f = 3, filters = [64, 64, 256], s = 1)\n",
"    X = identity_block(X, 3, [64, 64, 256])\n",
"    X = identity_block(X, 3, [64, 64, 256])\n",
"\n",
"    ### START CODE HERE\n",
"    \n",
"    ## Stage 3 (\u22484 lines)\n",
"    X = convolutional_block(X, f = 3, filters = [128, 128, 512], s = 2)\n",
"    \n",
"    X = identity_block(X, 3, [128, 128, 512])\n",
"    X = identity_block(X, 3, [128, 128, 512])\n",
"    X = identity_block(X, 3, [128, 128, 512])\n",
"\n",
"    # Stage 4 (\u22486 lines)\n",
"    X = convolutional_block(X, f = 3, filters = [256, 256, 1024], s = 2)\n",
"    \n",
"    X = identity_block(X, 3, [256, 256, 1024])\n",
"    X = identity_block(X, 3, [256, 256, 1024])\n",
"    X = identity_block(X, 3, [256, 256, 1024])\n",
"    X = identity_block(X, 3, [256, 256, 1024])\n",
"    X = identity_block(X, 3, [256, 256, 1024])\n",
"\n",
"    # Stage 5 (\u22483 lines)\n",
"    X = convolutional_block(X, f = 3, filters = [512, 512, 2048], s = 2)\n",
"    \n",
"    X = identity_block(X, 3, [512, 512, 2048])\n",
"    X = identity_block(X, 3, [512, 512, 2048])\n",
"\n",
"    # AVGPOOL (\u22481 line). Use \"X = AveragePooling2D()(X)\"\n",
"    X = AveragePooling2D(pool_size=(2, 2))(X)\n",
"    \n",
"    ### END CODE HERE\n",
"\n",
"    # output layer\n",
"    X = Flatten()(X)\n",
"    X = Dense(classes, activation='softmax', kernel_initializer = glorot_uniform(seed=0))(X)\n",
"    \n",
"    model = Model(inputs = X_input, outputs = X)\n",
"    return model"
],
}

for marker, new_source in solutions.items():
    found = False
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if marker in src:
                cell["source"] = new_source
                print(f"Replaced: {marker.strip()}")
                found = True
                break
    if not found:
        print(f"NOT FOUND: {marker}")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("\nMOOC4/W2A1 Residual_Networks.ipynb saved successfully.")
