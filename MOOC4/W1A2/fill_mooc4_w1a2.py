import json

nb_path = r"e:\SU26\DPL302m\Cousera\MOOC4\W1A2\Convolution_model_Application.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

solutions = {

"# GRADED FUNCTION: happyModel": [
"# GRADED FUNCTION: happyModel\n",
"\n",
"def happyModel():\n",
"    \"\"\"\n",
"    Implements the forward propagation for the binary classification model:\n",
"    ZEROPAD2D -> CONV2D -> BATCHNORM -> RELU -> MAXPOOL -> FLATTEN -> DENSE\n",
"    Returns: model -- TF Keras model\n",
"    \"\"\"\n",
"    model = tf.keras.Sequential([\n",
"            ## ZeroPadding2D with padding 3, input shape of 64 x 64 x 3\n",
"            \n",
"            ## Conv2D with 32 7x7 filters and stride of 1\n",
"            \n",
"            ## BatchNormalization for axis 3\n",
"            \n",
"            ## ReLU\n",
"            \n",
"            ## Max Pooling 2D with default parameters\n",
"            \n",
"            ## Flatten layer\n",
"            \n",
"            ## Dense layer with 1 unit for output & 'sigmoid' activation\n",
"            \n",
"            # YOUR CODE STARTS HERE\n",
"            tfl.ZeroPadding2D(padding=3, input_shape=(64, 64, 3)),\n",
"            tfl.Conv2D(filters=32, kernel_size=(7, 7), strides=(1, 1)),\n",
"            tfl.BatchNormalization(axis=3),\n",
"            tfl.ReLU(),\n",
"            tfl.MaxPool2D(),\n",
"            tfl.Flatten(),\n",
"            tfl.Dense(units=1, activation='sigmoid'),\n",
"            \n",
"            # YOUR CODE ENDS HERE\n",
"        ])\n",
"    return model"
],

"# GRADED FUNCTION: convolutional_model": [
"# GRADED FUNCTION: convolutional_model\n",
"\n",
"def convolutional_model(input_shape):\n",
"    \"\"\"\n",
"    Implements the forward propagation for the model:\n",
"    CONV2D -> RELU -> MAXPOOL -> CONV2D -> RELU -> MAXPOOL -> FLATTEN -> DENSE\n",
"    Returns: model -- TF Keras model\n",
"    \"\"\"\n",
"    input_img = tf.keras.Input(shape=input_shape)\n",
"    ## CONV2D: 8 filters 4x4, stride of 1, padding 'SAME'\n",
"    # Z1 = None\n",
"    ## RELU\n",
"    # A1 = None\n",
"    ## MAXPOOL: window 8x8, stride 8, padding 'SAME'\n",
"    # P1 = None\n",
"    ## CONV2D: 16 filters 2x2, stride 1, padding 'SAME'\n",
"    # Z2 = None\n",
"    ## RELU\n",
"    # A2 = None\n",
"    ## MAXPOOL: window 4x4, stride 4, padding 'SAME'\n",
"    # P2 = None\n",
"    ## FLATTEN\n",
"    # F = None\n",
"    ## Dense layer\n",
"    ## 6 neurons in output layer. Hint: one of the arguments should be \"activation='softmax'\" \n",
"    # outputs = None\n",
"    # YOUR CODE STARTS HERE\n",
"    Z1 = tfl.Conv2D(filters=8, kernel_size=(4, 4), strides=(1, 1), padding='same')(input_img)\n",
"    A1 = tfl.ReLU()(Z1)\n",
"    P1 = tfl.MaxPool2D(pool_size=(8, 8), strides=(8, 8), padding='same')(A1)\n",
"    Z2 = tfl.Conv2D(filters=16, kernel_size=(2, 2), strides=(1, 1), padding='same')(P1)\n",
"    A2 = tfl.ReLU()(Z2)\n",
"    P2 = tfl.MaxPool2D(pool_size=(4, 4), strides=(4, 4), padding='same')(A2)\n",
"    F = tfl.Flatten()(P2)\n",
"    outputs = tfl.Dense(units=6, activation='softmax')(F)\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    model = tf.keras.Model(inputs=input_img, outputs=outputs)\n",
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
print("\nMOOC4/W1A2 saved successfully.")
