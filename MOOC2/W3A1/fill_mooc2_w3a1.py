import json

nb_path = r"e:\SU26\DPL302m\Cousera\MOOC2\W3A1\Tensorflow_introduction.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

solutions = {

"# GRADED FUNCTION: linear_function": [
"# GRADED FUNCTION: linear_function\n",
"\n",
"def linear_function():\n",
"    \"\"\"\n",
"    Implements a linear function: Y = WX + b\n",
"    Returns: Y\n",
"    \"\"\"\n",
"    np.random.seed(1)\n",
"    \"\"\"\n",
"    Note, to ensure that the \"random\" numbers generated match the expected results,\n",
"    please create the variables in the order given in the starting code below.\n",
"    (Do not re-arrange the order).\n",
"    \"\"\"\n",
"    # (approx. 4 lines)\n",
"    # X = ...\n",
"    # W = ...\n",
"    # b = ...\n",
"    # Y = ...\n",
"    # YOUR CODE STARTS HERE\n",
"    X = tf.constant(np.random.randn(3, 1), name=\"X\")\n",
"    W = tf.constant(np.random.randn(4, 3), name=\"W\")\n",
"    b = tf.constant(np.random.randn(4, 1), name=\"b\")\n",
"    Y = tf.add(tf.matmul(W, X), b)\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    return Y"
],

"# GRADED FUNCTION: sigmoid": [
"# GRADED FUNCTION: sigmoid\n",
"\n",
"def sigmoid(z):\n",
"    \n",
"    \"\"\"\n",
"    Computes the sigmoid of z\n",
"    Arguments: z -- input value, scalar or vector\n",
"    Returns: a -- (tf.float32) the sigmoid of z\n",
"    \"\"\"\n",
"    # tf.keras.activations.sigmoid requires float16, float32, float64, complex64, or complex128.\n",
"    \n",
"    # (approx. 2 lines)\n",
"    # z = ...\n",
"    # a = ...\n",
"    # YOUR CODE STARTS HERE\n",
"    z = tf.cast(z, tf.float32)\n",
"    a = tf.keras.activations.sigmoid(z)\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    return a\n"
],

"# GRADED FUNCTION: one_hot_matrix": [
"# GRADED FUNCTION: one_hot_matrix\n",
"def one_hot_matrix(label, C=6):\n",
"    \"\"\"\n",
"    Computes the one hot encoding for a single label\n",
"    Arguments: label -- (int) Categorical labels, C -- (int) Number of classes\n",
"    Returns: one_hot -- tf.Tensor A one-dimensional tensor with the one hot encoding.\n",
"    \"\"\"\n",
"    # (approx. 1 line)\n",
"    # one_hot = None(None(None, None, None), shape=[C, ]) \n",
"    # YOUR CODE STARTS HERE\n",
"    one_hot = tf.reshape(tf.one_hot(label, C, axis=0), shape=[C, ])\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    return one_hot"
],

"# GRADED FUNCTION: initialize_parameters": [
"# GRADED FUNCTION: initialize_parameters\n",
"\n",
"def initialize_parameters():\n",
"    \"\"\"\n",
"    Initializes parameters to build a neural network with TensorFlow.\n",
"    Shapes: W1:[25,12288] b1:[25,1] W2:[12,25] b2:[12,1] W3:[6,12] b3:[6,1]\n",
"    Returns: parameters -- dictionary of tensors\n",
"    \"\"\"\n",
"    initializer = tf.keras.initializers.GlorotNormal(seed=1)   \n",
"    #(approx. 6 lines of code)\n",
"    # W1 = ...\n",
"    # b1 = ...\n",
"    # W2 = ...\n",
"    # b2 = ...\n",
"    # W3 = ...\n",
"    # b3 = ...\n",
"    # YOUR CODE STARTS HERE\n",
"    W1 = tf.Variable(initializer(shape=(25, 12288)))\n",
"    b1 = tf.Variable(initializer(shape=(25, 1)))\n",
"    W2 = tf.Variable(initializer(shape=(12, 25)))\n",
"    b2 = tf.Variable(initializer(shape=(12, 1)))\n",
"    W3 = tf.Variable(initializer(shape=(6, 12)))\n",
"    b3 = tf.Variable(initializer(shape=(6, 1)))\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    parameters = {\"W1\": W1, \"b1\": b1, \"W2\": W2, \"b2\": b2, \"W3\": W3, \"b3\": b3}\n",
"    return parameters"
],

"# GRADED FUNCTION: forward_propagation": [
"# GRADED FUNCTION: forward_propagation\n",
"\n",
"def forward_propagation(X, parameters):\n",
"    \"\"\"\n",
"    Implements the forward propagation: LINEAR -> RELU -> LINEAR -> RELU -> LINEAR\n",
"    Returns: Z3 -- output of the last LINEAR unit\n",
"    \"\"\"\n",
"    W1 = parameters['W1']\n",
"    b1 = parameters['b1']\n",
"    W2 = parameters['W2']\n",
"    b2 = parameters['b2']\n",
"    W3 = parameters['W3']\n",
"    b3 = parameters['b3']\n",
"    #(approx. 5 lines)                   # Numpy Equivalents (NumPy not to be used. Use TF API):\n",
"    # Z1 = ...                           # Z1 = np.dot(W1, X) + b1\n",
"    # A1 = ...                           # A1 = relu(Z1)\n",
"    # Z2 = ...                           # Z2 = np.dot(W2, A1) + b2\n",
"    # A2 = ...                           # A2 = relu(Z2)\n",
"    # Z3 = ...                           # Z3 = np.dot(W3, A2) + b3\n",
"    # YOUR CODE STARTS HERE\n",
"    Z1 = tf.math.add(tf.linalg.matmul(W1, X), b1)\n",
"    A1 = tf.keras.activations.relu(Z1)\n",
"    Z2 = tf.math.add(tf.linalg.matmul(W2, A1), b2)\n",
"    A2 = tf.keras.activations.relu(Z2)\n",
"    Z3 = tf.math.add(tf.linalg.matmul(W3, A2), b3)\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    return Z3"
],

"# GRADED FUNCTION: compute_total_loss ": [
"# GRADED FUNCTION: compute_total_loss \n",
"\n",
"def compute_total_loss(logits, labels):\n",
"    \"\"\"\n",
"    Computes the total loss\n",
"    Arguments: logits -- output of forward propagation (6, num_examples)\n",
"               labels -- true labels, same shape as logits\n",
"    Returns: total_loss - Tensor of the total loss value\n",
"    \"\"\"\n",
"    #(1 line of code)\n",
"    # remember to set `from_logits=True`\n",
"    # total_loss = ...\n",
"    # YOUR CODE STARTS HERE\n",
"    total_loss = tf.reduce_sum(tf.keras.losses.categorical_crossentropy(\n",
"        tf.transpose(labels), tf.transpose(logits), from_logits=True))\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    return total_loss"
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
print("\nMOOC2/W3A1 saved successfully.")
