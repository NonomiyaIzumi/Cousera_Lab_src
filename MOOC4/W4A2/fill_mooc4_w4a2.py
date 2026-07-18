import json

nb_path = r"e:\SU26\DPL302m\Cousera\MOOC4\W4A2\Art_Generation_with_Neural_Style_Transfer.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

solutions = {

"# GRADED FUNCTION: compute_content_cost": [
"# UNQ_C1\n",
"# GRADED FUNCTION: compute_content_cost\n",
"\n",
"def compute_content_cost(content_output, generated_output):\n",
"    \"\"\"\n",
"    Computes the content cost J_content(C,G)\n",
"    Returns: J_content -- scalar\n",
"    \"\"\"\n",
"    a_C = content_output[-1]\n",
"    a_G = generated_output[-1]\n",
"    \n",
"    ### START CODE HERE\n",
"    \n",
"    # Retrieve dimensions from a_G\n",
"    _, n_H, n_W, n_C = a_G.get_shape().as_list()\n",
"    \n",
"    # Reshape 'a_C' and 'a_G'\n",
"    # DO NOT reshape 'content_output' or 'generated_output'\n",
"    a_C_unrolled = tf.reshape(a_C, shape=[1, n_H * n_W, n_C])\n",
"    a_G_unrolled = tf.reshape(a_G, shape=[1, n_H * n_W, n_C])\n",
"    \n",
"    # compute the cost with tensorflow\n",
"    J_content = tf.reduce_sum(tf.square(tf.subtract(a_C_unrolled, a_G_unrolled))) / (4 * n_H * n_W * n_C)\n",
"    \n",
"    ### END CODE HERE\n",
"    \n",
"    return J_content"
],

"# GRADED FUNCTION: gram_matrix": [
"# UNQ_C2\n",
"# GRADED FUNCTION: gram_matrix\n",
"\n",
"def gram_matrix(A):\n",
"    \"\"\"\n",
"    Argument:\n",
"    A -- matrix of shape (n_C, n_H*n_W)\n",
"    Returns:\n",
"    GA -- Gram matrix of A, of shape (n_C, n_C)\n",
"    \"\"\"  \n",
"    ### START CODE HERE\n",
"    \n",
"    GA = tf.matmul(A, tf.transpose(A))\n",
"    \n",
"    ### END CODE HERE\n",
"\n",
"    return GA"
],

"# GRADED FUNCTION: compute_layer_style_cost": [
"# UNQ_C3\n",
"# GRADED FUNCTION: compute_layer_style_cost\n",
"\n",
"def compute_layer_style_cost(a_S, a_G):\n",
"    \"\"\"\n",
"    Arguments:\n",
"    a_S -- tensor of dimension (1, n_H, n_W, n_C)\n",
"    a_G -- tensor of dimension (1, n_H, n_W, n_C)\n",
"    Returns:\n",
"    J_style_layer -- scalar\n",
"    \"\"\"\n",
"    ### START CODE HERE\n",
"    \n",
"    # Retrieve dimensions from a_G\n",
"    _, n_H, n_W, n_C = a_G.get_shape().as_list()\n",
"    \n",
"    # Reshape the tensors from (1, n_H, n_W, n_C) to (n_C, n_H * n_W)\n",
"    a_S = tf.reshape(tf.transpose(a_S, perm=[0, 3, 1, 2]), shape=[n_C, n_H * n_W])\n",
"    a_G = tf.reshape(tf.transpose(a_G, perm=[0, 3, 1, 2]), shape=[n_C, n_H * n_W])\n",
"\n",
"    # Computing gram_matrices for both images S and G\n",
"    GS = gram_matrix(a_S)\n",
"    GG = gram_matrix(a_G)\n",
"\n",
"    # Computing the loss\n",
"    J_style_layer = tf.reduce_sum(tf.square(tf.subtract(GS, GG))) / (4 * (n_C ** 2) * ((n_H * n_W) ** 2))\n",
"    \n",
"    ### END CODE HERE\n",
"    \n",
"    return J_style_layer"
],

"# GRADED FUNCTION: total_cost": [
"# UNQ_C4\n",
"# GRADED FUNCTION: total_cost\n",
"@tf.function()\n",
"def total_cost(J_content, J_style, alpha = 10, beta = 40):\n",
"    \"\"\"\n",
"    Computes the total cost function J(G) = alpha*J_content + beta*J_style\n",
"    Returns: J -- scalar\n",
"    \"\"\"\n",
"    ### START CODE HERE\n",
"    \n",
"    J = alpha * J_content + beta * J_style\n",
"    \n",
"    ### START CODE HERE\n",
"\n",
"    return J"
],

"# GRADED FUNCTION: train_step": [
"# UNQ_C5\n",
"# GRADED FUNCTION: train_step\n",
"\n",
"optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)\n",
"\n",
"@tf.function()\n",
"def train_step(generated_image):\n",
"    with tf.GradientTape() as tape:\n",
"        # In this function you must use the precomputed encoded images a_S and a_C\n",
"        \n",
"        ### START CODE HERE\n",
"        \n",
"        # Compute a_G as the vgg_model_outputs for the current generated image\n",
"        a_G = vgg_model_outputs(generated_image)\n",
"        \n",
"        # Compute the style cost\n",
"        J_style = compute_style_cost(a_S, a_G)\n",
"\n",
"        # Compute the content cost\n",
"        J_content = compute_content_cost(a_C, a_G)\n",
"        # Compute the total cost\n",
"        J = total_cost(J_content, J_style, alpha=10, beta=40)\n",
"        \n",
"        ### END CODE HERE\n",
"        \n",
"    grad = tape.gradient(J, generated_image)\n",
"\n",
"    optimizer.apply_gradients([(grad, generated_image)])\n",
"    generated_image.assign(clip_0_1(generated_image))\n",
"    # For grading purposes\n",
"    return J"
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
print("\nMOOC4/W4A2 Art_Generation_with_Neural_Style_Transfer.ipynb saved successfully.")
