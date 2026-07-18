import json

nb_path = r"e:\SU26\DPL302m\Cousera\MOOC4\W3A2\Image_segmentation_Unet_v2.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

solutions = {

"# GRADED FUNCTION: conv_block": [
"# UNQ_C1\n",
"# GRADED FUNCTION: conv_block\n",
"def conv_block(inputs=None, n_filters=32, dropout_prob=0, max_pooling=True):\n",
"    \"\"\"\n",
"    Convolutional downsampling block\n",
"    Arguments:\n",
"        inputs -- Input tensor\n",
"        n_filters -- Number of filters for the convolutional layers\n",
"        dropout_prob -- Dropout probability\n",
"        max_pooling -- Use MaxPooling2D to reduce the spatial dimensions\n",
"    Returns: next_layer, skip_connection\n",
"    \"\"\"\n",
"\n",
"    ### START CODE HERE\n",
"    conv = Conv2D(n_filters,   # Number of filters\n",
"                  3,           # Kernel size   \n",
"                  activation='relu',\n",
"                  padding='same',\n",
"                  kernel_initializer='he_normal')(inputs)\n",
"    conv = Conv2D(n_filters,   # Number of filters\n",
"                  3,           # Kernel size\n",
"                  activation='relu',\n",
"                  padding='same',\n",
"                  kernel_initializer='he_normal')(conv)\n",
"    ### END CODE HERE\n",
"    \n",
"    # if dropout_prob > 0 add a dropout layer, with the variable dropout_prob as parameter\n",
"    if dropout_prob > 0:\n",
"         ### START CODE HERE\n",
"        conv = Dropout(dropout_prob)(conv)\n",
"         ### END CODE HERE\n",
"         \n",
"        \n",
"    # if max_pooling is True add a MaxPooling2D with 2x2 pool_size\n",
"    if max_pooling:\n",
"        ### START CODE HERE\n",
"        next_layer = MaxPooling2D(pool_size=(2, 2))(conv)\n",
"        ### END CODE HERE\n",
"        \n",
"    else:\n",
"        next_layer = conv\n",
"        \n",
"    skip_connection = conv\n",
"    \n",
"    return next_layer, skip_connection"
],

"# GRADED FUNCTION: upsampling_block": [
"# UNQ_C2\n",
"# GRADED FUNCTION: upsampling_block\n",
"def upsampling_block(expansive_input, contractive_input, n_filters=32):\n",
"    \"\"\"\n",
"    Convolutional upsampling block\n",
"    Arguments:\n",
"        expansive_input -- Input tensor from previous layer\n",
"        contractive_input -- Input tensor from previous skip layer\n",
"        n_filters -- Number of filters for the convolutional layers\n",
"    Returns: conv -- Tensor output\n",
"    \"\"\"\n",
"    \n",
"    ### START CODE HERE\n",
"    up = Conv2DTranspose(\n",
"                 n_filters,    # number of filters\n",
"                 3,            # Kernel size\n",
"                 strides=(2, 2),\n",
"                 padding='same')(expansive_input)\n",
"    \n",
"    # Merge the previous output and the contractive_input\n",
"    merge = concatenate([up, contractive_input], axis=3)\n",
"    conv = Conv2D(n_filters,   # Number of filters\n",
"                 3,            # Kernel size\n",
"                 activation='relu',\n",
"                 padding='same',\n",
"                 kernel_initializer='he_normal')(merge)\n",
"    conv = Conv2D(n_filters,   # Number of filters\n",
"                 3,            # Kernel size\n",
"                 activation='relu',\n",
"                 padding='same',\n",
"                 kernel_initializer='he_normal')(conv)\n",
"    ### END CODE HERE\n",
"    \n",
"    return conv"
],

"# GRADED FUNCTION: unet_model": [
"# UNQ_C3\n",
"# GRADED FUNCTION: unet_model\n",
"def unet_model(input_size=(96, 128, 3), n_filters=32, n_classes=23):\n",
"    \"\"\"\n",
"    Unet model\n",
"    Arguments:\n",
"        input_size -- Input shape \n",
"        n_filters -- Number of filters for the convolutional layers\n",
"        n_classes -- Number of output classes\n",
"    Returns: model -- tf.keras.Model\n",
"    \"\"\"\n",
"    inputs = Input(input_size)\n",
"    # Contracting Path (encoding)\n",
"    # Add a conv_block with the inputs of the unet_ model and n_filters\n",
"    ### START CODE HERE\n",
"    cblock1 = conv_block(inputs, n_filters)\n",
"    # Chain the first element of the output of each block to be the input of the next conv_block. \n",
"    # Double the number of filters at each new step\n",
"    cblock2 = conv_block(cblock1[0], n_filters * 2)\n",
"    cblock3 = conv_block(cblock2[0], n_filters * 4)\n",
"    cblock4 = conv_block(cblock3[0], n_filters * 8, dropout_prob=0.3) # Include a dropout_prob of 0.3 for this layer\n",
"    # Include a dropout_prob of 0.3 for this layer, and avoid the max_pooling layer\n",
"    cblock5 = conv_block(cblock4[0], n_filters * 16, dropout_prob=0.3, max_pooling=False)\n",
"    ### END CODE HERE\n",
"    \n",
"    # Expanding Path (decoding)\n",
"    # Add the first upsampling_block.\n",
"    # Use the cblock5[0] as expansive_input and cblock4[1] as contractive_input and n_filters * 8\n",
"    ### START CODE HERE\n",
"    ublock6 = upsampling_block(cblock5[0], cblock4[1],  n_filters * 8)\n",
"    # Chain the output of the previous block as expansive_input and the corresponding contractive block output.\n",
"    # Note that you must use the second element of the contractive block i.e before the maxpooling layer. \n",
"    # At each step, use half the number of filters of the previous block \n",
"    ublock7 = upsampling_block(ublock6, cblock3[1],  n_filters * 4)\n",
"    ublock8 = upsampling_block(ublock7, cblock2[1],  n_filters * 2)\n",
"    ublock9 = upsampling_block(ublock8, cblock1[1],  n_filters)\n",
"    ### END CODE HERE\n",
"\n",
"    conv9 = Conv2D(n_filters,\n",
"                 3,\n",
"                 activation='relu',\n",
"                 padding='same',\n",
"                 # set 'kernel_initializer' same as above exercises\n",
"                 kernel_initializer='he_normal')(ublock9)\n",
"\n",
"    # Add a Conv2D layer with n_classes filter, kernel size of 1 and a 'same' padding\n",
"    ### START CODE HERE\n",
"    conv10 = Conv2D(n_classes, 1, padding='same')(conv9)\n",
"    ### END CODE HERE\n",
"    \n",
"    model = tf.keras.Model(inputs=inputs, outputs=conv10)\n",
"\n",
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
                print(f"Replaced: {marker.strip()[:50]}")
                found = True
                break
    if not found:
        print(f"NOT FOUND: {marker.strip()[:50]}")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("\nMOOC4/W3A2 Image_segmentation_Unet_v2.ipynb saved successfully.")
