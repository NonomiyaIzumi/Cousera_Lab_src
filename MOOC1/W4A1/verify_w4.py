import json, sys
sys.stdout.reconfigure(encoding='utf-8')

def verify(nb_path, checks):
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    all_src = ""
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            all_src += "".join(cell["source"]) + "\n"
    all_ok = True
    for name, snippet in checks.items():
        ok = snippet in all_src
        print(f"[{'OK' if ok else 'MISS'}] {name}")
        if not ok: all_ok = False
    print(f"=> All passed: {all_ok}\n")

verify(r"e:\SU26\DPL302m\Cousera\W4A1\Building_your_Deep_Neural_Network_Step_by_Step.ipynb", {
    "Ex1 - W1 init":           "W1 = np.random.randn(n_h, n_x) * 0.01",
    "Ex2 - deep W loop":       "parameters['W' + str(l)] = np.random.randn(layer_dims[l], layer_dims[l-1]) * 0.01",
    "Ex3 - linear fwd Z":      "Z = np.dot(W, A) + b",
    "Ex4 - sigmoid branch":    "Z, linear_cache = linear_forward(A_prev, W, b)\n        A, activation_cache = sigmoid(Z)",
    "Ex4 - relu branch":       "Z, linear_cache = linear_forward(A_prev, W, b)\n        A, activation_cache = relu(Z)",
    "Ex5 - L_model_fwd relu":  "linear_activation_forward(A_prev, parameters['W' + str(l)], parameters['b' + str(l)], activation='relu')",
    "Ex5 - L_model_fwd sig":   "linear_activation_forward(A, parameters['W' + str(L)], parameters['b' + str(L)], activation='sigmoid')",
    "Ex6 - compute_cost":      "cost = (-1 / m) * (np.dot(Y, np.log(AL).T) + np.dot(1 - Y, np.log(1 - AL).T))",
    "Ex7 - dW":                "dW = (1 / m) * np.dot(dZ, A_prev.T)",
    "Ex7 - dA_prev":           "dA_prev = np.dot(W.T, dZ)",
    "Ex8 - relu_backward":     "dZ = relu_backward(dA, activation_cache)",
    "Ex8 - sigmoid_backward":  "dZ = sigmoid_backward(dA, activation_cache)",
    "Ex9 - dAL":               "dAL = - (np.divide(Y, AL) - np.divide(1 - Y, 1 - AL))",
    "Ex9 - sigmoid layer L":   "linear_activation_backward(dAL, current_cache, activation='sigmoid')",
    "Ex9 - relu loop":         "linear_activation_backward(grads[\"dA\" + str(l + 1)], current_cache, activation='relu')",
    "Ex10 - update W":         "parameters[\"W\" + str(l + 1)] = parameters[\"W\" + str(l + 1)] - learning_rate * grads[\"dW\" + str(l + 1)]",
})

verify(r"e:\SU26\DPL302m\Cousera\W4A2\Deep Neural Network - Application.ipynb", {
    "Ex1 - init params":       "parameters = initialize_parameters(n_x, n_h, n_y)",
    "Ex1 - fwd A1 relu":       "A1, cache1 = linear_activation_forward(X, W1, b1, activation='relu')",
    "Ex1 - fwd A2 sigmoid":    "A2, cache2 = linear_activation_forward(A1, W2, b2, activation='sigmoid')",
    "Ex1 - compute cost":      "cost = compute_cost(A2, Y)",
    "Ex1 - bwd sigmoid":       "dA1, dW2, db2 = linear_activation_backward(dA2, cache2, activation='sigmoid')",
    "Ex1 - bwd relu":          "dA0, dW1, db1 = linear_activation_backward(dA1, cache1, activation='relu')",
    "Ex1 - update params":     "parameters = update_parameters(parameters, grads, learning_rate)",
    "Ex2 - deep init":         "parameters = initialize_parameters_deep(layers_dims)",
    "Ex2 - L_model_forward":   "AL, caches = L_model_forward(X, parameters)",
    "Ex2 - deep cost":         "cost = compute_cost(AL, Y)",
    "Ex2 - L_model_backward":  "grads = L_model_backward(AL, Y, caches)",
    "Ex2 - deep update":       "parameters = update_parameters(parameters, grads, learning_rate)",
})
