import json

nb_path = r"e:\SU26\DPL302m\Cousera\MOOC4\W2A2\Transfer_learning_with_MobileNet_v1.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

solutions = {

"# GRADED FUNCTION: data_augmenter": [
"# UNQ_C1\n",
"# GRADED FUNCTION: data_augmenter\n",
"def data_augmenter():\n",
"    '''\n",
"    Create a Sequential model composed of 2 layers\n",
"    Returns:\n",
"        tf.keras.Sequential\n",
"    '''\n",
"    ### START CODE HERE\n",
"    data_augmentation = tf.keras.Sequential()\n",
"    data_augmentation.add(RandomFlip('horizontal'))\n",
"    data_augmentation.add(RandomRotation(0.2))\n",
"    ### END CODE HERE\n",
"    \n",
"    return data_augmentation"
],

"# GRADED FUNCTION\n": [
"# UNQ_C2\n",
"# GRADED FUNCTION\n",
"def alpaca_model(image_shape=IMG_SIZE, data_augmentation=data_augmenter()):\n",
"    ''' Define a tf.keras model for binary classification out of the MobileNetV2 model\n",
"    Arguments:\n",
"        image_shape -- Image width and height\n",
"        data_augmentation -- data augmentation function\n",
"    Returns:\n",
"        tf.keras.model\n",
"    '''\n",
"    \n",
"    input_shape = image_shape + (3,)\n",
"    \n",
"    ### START CODE HERE\n",
"    \n",
"    base_model_path=\"imagenet_base_model/without_top_mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_160_no_top.h5\"\n",
"    \n",
"    base_model = tf.keras.applications.MobileNetV2(input_shape=input_shape,\n",
"                                                   include_top=False, # <== Important!!!!\n",
"                                                   weights=base_model_path)\n",
"    \n",
"    # freeze the base model by making it non trainable\n",
"    base_model.trainable = False\n",
"\n",
"    # create the input layer (Same as the imageNetv2 input size)\n",
"    inputs = tf.keras.Input(shape=input_shape)\n",
"    \n",
"    # apply data augmentation to the inputs\n",
"    x = data_augmentation(inputs)\n",
"    \n",
"    # data preprocessing using the same weights the model was trained on\n",
"    x = preprocess_input(x)\n",
"    \n",
"    # set training to False to avoid keeping track of statistics in the batch norm layer\n",
"    x = base_model(x, training=False)\n",
"    \n",
"    # add the new Binary classification layers\n",
"    # use global avg pooling to summarize the info in each channel\n",
"    x = tfl.GlobalAveragePooling2D()(x)\n",
"    # include dropout with probability of 0.2 to avoid overfitting\n",
"    x = tfl.Dropout(0.2)(x)\n",
"        \n",
"    # use a prediction layer with one neuron (as a binary classifier only needs one)\n",
"    outputs = tfl.Dense(1)(x)\n",
"    \n",
"    ### END CODE HERE\n",
"    \n",
"    model = tf.keras.Model(inputs, outputs)\n",
"    \n",
"    return model"
],

"# UNQ_C3\n": [
"# UNQ_C3\n",
"base_model = model2.layers[4]\n",
"base_model.trainable = True\n",
"# Let's take a look to see how many layers are in the base model\n",
"print(\"Number of layers in the base model: \", len(base_model.layers))\n",
"\n",
"# Fine-tune from this layer onwards\n",
"fine_tune_at = 120\n",
"\n",
"### START CODE HERE\n",
"\n",
"# Freeze all the layers before the `fine_tune_at` layer\n",
"for layer in base_model.layers[:fine_tune_at]:\n",
"    layer.trainable = False\n",
"    \n",
"# Define a BinaryCrossentropy loss function. Use from_logits=True\n",
"loss_function = tf.keras.losses.BinaryCrossentropy(from_logits=True)\n",
"# Define an Adam optimizer with a learning rate of 0.1 * base_learning_rate\n",
"optimizer = tf.keras.optimizers.Adam(lr=0.1 * base_learning_rate)\n",
"# Use accuracy as evaluation metric\n",
"metrics = ['accuracy']\n",
"\n",
"### END CODE HERE\n",
"\n",
"model2.compile(loss=loss_function,\n",
"              optimizer = optimizer,\n",
"              metrics=metrics)"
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
print("\nMOOC4/W2A2 Transfer_learning_with_MobileNet_v1.ipynb saved successfully.")
