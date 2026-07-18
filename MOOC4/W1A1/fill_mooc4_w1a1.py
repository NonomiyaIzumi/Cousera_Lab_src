import json

nb_path = r"e:\SU26\DPL302m\Cousera\MOOC4\W1A1\Convolution_model_Step_by_Step_v1.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

solutions = {

"# GRADED FUNCTION: zero_pad": [
"# GRADED FUNCTION: zero_pad\n",
"\n",
"def zero_pad(X, pad):\n",
"    \"\"\"\n",
"    Pad with zeros all images of the dataset X.\n",
"    Arguments: X -- (m, n_H, n_W, n_C), pad -- integer\n",
"    Returns: X_pad -- (m, n_H+2*pad, n_W+2*pad, n_C)\n",
"    \"\"\"\n",
"    #(\u2248 1 line)\n",
"    # X_pad = None\n",
"    # YOUR CODE STARTS HERE\n",
"    X_pad = np.pad(X, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode='constant', constant_values=(0, 0))\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    return X_pad"
],

"# GRADED FUNCTION: conv_single_step": [
"# GRADED FUNCTION: conv_single_step\n",
"\n",
"def conv_single_step(a_slice_prev, W, b):\n",
"    \"\"\"\n",
"    Apply one filter on a single slice of the input.\n",
"    Arguments: a_slice_prev -- (f,f,n_C_prev), W -- (f,f,n_C_prev), b -- (1,1,1)\n",
"    Returns: Z -- scalar\n",
"    \"\"\"\n",
"    #(\u2248 3 lines of code)\n",
"    # s = None\n",
"    # Z = None\n",
"    # Z = None\n",
"    # YOUR CODE STARTS HERE\n",
"    s = np.multiply(a_slice_prev, W)\n",
"    Z = np.sum(s)\n",
"    Z = Z + float(b)\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    return Z"
],

"# GRADED FUNCTION: conv_forward": [
"# GRADED FUNCTION: conv_forward\n",
"\n",
"def conv_forward(A_prev, W, b, hparameters):\n",
"    \"\"\"\n",
"    Implements the forward propagation for a convolution function.\n",
"    Returns: Z -- (m, n_H, n_W, n_C), cache\n",
"    \"\"\"\n",
"    # Retrieve dimensions from A_prev's shape (\u22481 line)  \n",
"    # (m, n_H_prev, n_W_prev, n_C_prev) = None\n",
"    # Retrieve dimensions from W's shape (\u22481 line)\n",
"    # (f, f, n_C_prev, n_C) = None\n",
"    # Retrieve information from \"hparameters\" (\u22482 lines)\n",
"    # stride = None\n",
"    # pad = None\n",
"    # Compute the dimensions of the CONV output volume\n",
"    # n_H = None\n",
"    # n_W = None\n",
"    # Initialize the output volume Z with zeros.\n",
"    # Z = None\n",
"    # Create A_prev_pad by padding A_prev\n",
"    # A_prev_pad = None\n",
"    # YOUR CODE STARTS HERE\n",
"    (m, n_H_prev, n_W_prev, n_C_prev) = A_prev.shape\n",
"    (f, f, n_C_prev, n_C) = W.shape\n",
"    stride = hparameters[\"stride\"]\n",
"    pad = hparameters[\"pad\"]\n",
"    n_H = int((n_H_prev - f + 2 * pad) / stride) + 1\n",
"    n_W = int((n_W_prev - f + 2 * pad) / stride) + 1\n",
"    Z = np.zeros((m, n_H, n_W, n_C))\n",
"    A_prev_pad = zero_pad(A_prev, pad)\n",
"    for i in range(m):\n",
"        a_prev_pad = A_prev_pad[i]\n",
"        for h in range(n_H):\n",
"            vert_start = h * stride\n",
"            vert_end = vert_start + f\n",
"            for w in range(n_W):\n",
"                horiz_start = w * stride\n",
"                horiz_end = horiz_start + f\n",
"                for c in range(n_C):\n",
"                    a_slice_prev = a_prev_pad[vert_start:vert_end, horiz_start:horiz_end, :]\n",
"                    weights = W[:, :, :, c]\n",
"                    biases = b[:, :, :, c]\n",
"                    Z[i, h, w, c] = conv_single_step(a_slice_prev, weights, biases)\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    cache = (A_prev, W, b, hparameters)\n",
"    return Z, cache"
],

"# GRADED FUNCTION: pool_forward": [
"# GRADED FUNCTION: pool_forward\n",
"\n",
"def pool_forward(A_prev, hparameters, mode=\"max\"):\n",
"    \"\"\"\n",
"    Implements the forward pass of the pooling layer.\n",
"    Returns: A -- (m, n_H, n_W, n_C), cache\n",
"    \"\"\"\n",
"    (m, n_H_prev, n_W_prev, n_C_prev) = A_prev.shape\n",
"    f = hparameters[\"f\"]\n",
"    stride = hparameters[\"stride\"]\n",
"    n_H = int(1 + (n_H_prev - f) / stride)\n",
"    n_W = int(1 + (n_W_prev - f) / stride)\n",
"    n_C = n_C_prev\n",
"    A = np.zeros((m, n_H, n_W, n_C))\n",
"    # YOUR CODE STARTS HERE\n",
"    for i in range(m):\n",
"        for h in range(n_H):\n",
"            vert_start = h * stride\n",
"            vert_end = vert_start + f\n",
"            for w in range(n_W):\n",
"                horiz_start = w * stride\n",
"                horiz_end = horiz_start + f\n",
"                for c in range(n_C):\n",
"                    a_prev_slice = A_prev[i, vert_start:vert_end, horiz_start:horiz_end, c]\n",
"                    if mode == \"max\":\n",
"                        A[i, h, w, c] = np.max(a_prev_slice)\n",
"                    elif mode == \"average\":\n",
"                        A[i, h, w, c] = np.mean(a_prev_slice)\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    cache = (A_prev, hparameters)\n",
"    return A, cache"
],
}

# Optional/ungraded exercises (Ex5-Ex8)
optional_solutions = {

"def conv_backward(dZ, cache):": [
"def conv_backward(dZ, cache):\n",
"    \"\"\"\n",
"    Implement the backward propagation for a convolution function.\n",
"    Returns: dA_prev, dW, db\n",
"    \"\"\"\n",
"    # YOUR CODE STARTS HERE\n",
"    (A_prev, W, b, hparameters) = cache\n",
"    (m, n_H_prev, n_W_prev, n_C_prev) = A_prev.shape\n",
"    (f, f, n_C_prev, n_C) = W.shape\n",
"    stride = hparameters[\"stride\"]\n",
"    pad = hparameters[\"pad\"]\n",
"    (m, n_H, n_W, n_C) = dZ.shape\n",
"    dA_prev = np.zeros((m, n_H_prev, n_W_prev, n_C_prev))\n",
"    dW = np.zeros((f, f, n_C_prev, n_C))\n",
"    db = np.zeros((1, 1, 1, n_C))\n",
"    A_prev_pad = zero_pad(A_prev, pad)\n",
"    dA_prev_pad = zero_pad(dA_prev, pad)\n",
"    for i in range(m):\n",
"        a_prev_pad = A_prev_pad[i]\n",
"        da_prev_pad = dA_prev_pad[i]\n",
"        for h in range(n_H):\n",
"            for w in range(n_W):\n",
"                for c in range(n_C):\n",
"                    vert_start = h * stride\n",
"                    vert_end = vert_start + f\n",
"                    horiz_start = w * stride\n",
"                    horiz_end = horiz_start + f\n",
"                    a_slice = a_prev_pad[vert_start:vert_end, horiz_start:horiz_end, :]\n",
"                    da_prev_pad[vert_start:vert_end, horiz_start:horiz_end, :] += W[:,:,:,c] * dZ[i, h, w, c]\n",
"                    dW[:,:,:,c] += a_slice * dZ[i, h, w, c]\n",
"                    db[:,:,:,c] += dZ[i, h, w, c]\n",
"        dA_prev[i, :, :, :] = da_prev_pad[pad:-pad, pad:-pad, :]\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    assert(dA_prev.shape == (m, n_H_prev, n_W_prev, n_C_prev))\n",
"    return dA_prev, dW, db"
],

"def create_mask_from_window(x):": [
"def create_mask_from_window(x):\n",
"    \"\"\"\n",
"    Creates a mask from an input matrix x, to identify the max entry.\n",
"    Returns: mask -- same shape as x, True at max position\n",
"    \"\"\"\n",
"    # (\u22481 line)\n",
"    # mask = None\n",
"    # YOUR CODE STARTS HERE\n",
"    mask = (x == np.max(x))\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    return mask"
],

"def distribute_value(dz, shape):": [
"def distribute_value(dz, shape):\n",
"    \"\"\"\n",
"    Distributes the input value dz through a matrix of dimension shape.\n",
"    Returns: a -- (n_H, n_W)\n",
"    \"\"\"\n",
"    # (n_H, n_W) = None\n",
"    # average = None\n",
"    # a = None\n",
"    # YOUR CODE STARTS HERE\n",
"    (n_H, n_W) = shape\n",
"    average = dz / (n_H * n_W)\n",
"    a = np.ones(shape) * average\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    return a"
],

"def pool_backward(dA, cache, mode = \"max\"):": [
"def pool_backward(dA, cache, mode=\"max\"):\n",
"    \"\"\"\n",
"    Implements the backward pass of the pooling layer.\n",
"    Returns: dA_prev\n",
"    \"\"\"\n",
"    # YOUR CODE STARTS HERE\n",
"    (A_prev, hparameters) = cache\n",
"    stride = hparameters[\"stride\"]\n",
"    f = hparameters[\"f\"]\n",
"    m, n_H_prev, n_W_prev, n_C_prev = A_prev.shape\n",
"    m, n_H, n_W, n_C = dA.shape\n",
"    dA_prev = np.zeros(A_prev.shape)\n",
"    for i in range(m):\n",
"        a_prev = A_prev[i]\n",
"        for h in range(n_H):\n",
"            for w in range(n_W):\n",
"                for c in range(n_C):\n",
"                    vert_start = h * stride\n",
"                    vert_end = vert_start + f\n",
"                    horiz_start = w * stride\n",
"                    horiz_end = horiz_start + f\n",
"                    if mode == \"max\":\n",
"                        a_prev_slice = a_prev[vert_start:vert_end, horiz_start:horiz_end, c]\n",
"                        mask = create_mask_from_window(a_prev_slice)\n",
"                        dA_prev[i, vert_start:vert_end, horiz_start:horiz_end, c] += mask * dA[i, h, w, c]\n",
"                    elif mode == \"average\":\n",
"                        da = dA[i, h, w, c]\n",
"                        shape = (f, f)\n",
"                        dA_prev[i, vert_start:vert_end, horiz_start:horiz_end, c] += distribute_value(da, shape)\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    assert(dA_prev.shape == A_prev.shape)\n",
"    return dA_prev"
],
}

# Fill graded functions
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

# Fill optional functions (match by function def signature)
for marker, new_source in optional_solutions.items():
    found = False
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if marker in src:
                cell["source"] = new_source
                print(f"Replaced (optional): {marker.strip()}")
                found = True
                break
    if not found:
        print(f"NOT FOUND (optional): {marker}")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("\nMOOC4/W1A1 saved successfully.")
