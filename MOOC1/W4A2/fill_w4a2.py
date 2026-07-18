import json

nb_path = r"e:\SU26\DPL302m\Cousera\W4A2\Deep Neural Network - Application.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

solutions = {

"# GRADED FUNCTION: two_layer_model": [
"# GRADED FUNCTION: two_layer_model\n",
"\n",
"def two_layer_model(X, Y, layers_dims, learning_rate=0.0075, num_iterations=3000, print_cost=False):\n",
"    \"\"\"\n",
"    Implements a two-layer neural network: LINEAR->RELU->LINEAR->SIGMOID.\n",
"    Returns: parameters, costs\n",
"    \"\"\"\n",
"    np.random.seed(1)\n",
"    grads = {}\n",
"    costs = []\n",
"    m = X.shape[1]\n",
"    (n_x, n_h, n_y) = layers_dims\n",
"    # Initialize parameters dictionary\n",
"    #(\u2248 1 line of code)\n",
"    # parameters = ...\n",
"    # YOUR CODE STARTS HERE\n",
"    parameters = initialize_parameters(n_x, n_h, n_y)\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    W1 = parameters[\"W1\"]\n",
"    b1 = parameters[\"b1\"]\n",
"    W2 = parameters[\"W2\"]\n",
"    b2 = parameters[\"b2\"]\n",
"    for i in range(0, num_iterations):\n",
"        # Forward propagation: LINEAR -> RELU -> LINEAR -> SIGMOID\n",
"        #(\u2248 2 lines of code)\n",
"        # A1, cache1 = ...\n",
"        # A2, cache2 = ...\n",
"        # YOUR CODE STARTS HERE\n",
"        A1, cache1 = linear_activation_forward(X, W1, b1, activation='relu')\n",
"        A2, cache2 = linear_activation_forward(A1, W2, b2, activation='sigmoid')\n",
"        \n",
"        # YOUR CODE ENDS HERE\n",
"        # Compute cost\n",
"        #(\u2248 1 line of code)\n",
"        # cost = ...\n",
"        # YOUR CODE STARTS HERE\n",
"        cost = compute_cost(A2, Y)\n",
"        \n",
"        # YOUR CODE ENDS HERE\n",
"        dA2 = - (np.divide(Y, A2) - np.divide(1 - Y, 1 - A2))\n",
"        # Backward propagation\n",
"        #(\u2248 2 lines of code)\n",
"        # dA1, dW2, db2 = ...\n",
"        # dA0, dW1, db1 = ...\n",
"        # YOUR CODE STARTS HERE\n",
"        dA1, dW2, db2 = linear_activation_backward(dA2, cache2, activation='sigmoid')\n",
"        dA0, dW1, db1 = linear_activation_backward(dA1, cache1, activation='relu')\n",
"        \n",
"        # YOUR CODE ENDS HERE\n",
"        grads['dW1'] = dW1\n",
"        grads['db1'] = db1\n",
"        grads['dW2'] = dW2\n",
"        grads['db2'] = db2\n",
"        # Update parameters.\n",
"        #(approx. 1 line of code)\n",
"        # parameters = ...\n",
"        # YOUR CODE STARTS HERE\n",
"        parameters = update_parameters(parameters, grads, learning_rate)\n",
"        \n",
"        # YOUR CODE ENDS HERE\n",
"        W1 = parameters[\"W1\"]\n",
"        b1 = parameters[\"b1\"]\n",
"        W2 = parameters[\"W2\"]\n",
"        b2 = parameters[\"b2\"]\n",
"        if print_cost and (i % 100 == 0 or i == num_iterations - 1):\n",
"            print(\"Cost after iteration {}: {}\".format(i, np.squeeze(cost)))\n",
"        if i % 100 == 0:\n",
"            costs.append(cost)\n",
"    return parameters, costs\n",
"\n",
"def plot_costs(costs, learning_rate=0.0075):\n",
"    plt.plot(np.squeeze(costs))\n",
"    plt.ylabel('cost')\n",
"    plt.xlabel('iterations (per hundreds)')\n",
"    plt.title(\"Learning rate =\" + str(learning_rate))\n",
"    plt.show()"
],

"# GRADED FUNCTION: L_layer_model": [
"# GRADED FUNCTION: L_layer_model\n",
"\n",
"def L_layer_model(X, Y, layers_dims, learning_rate=0.0075, num_iterations=3000, print_cost=False):\n",
"    \"\"\"\n",
"    Implements a L-layer neural network: [LINEAR->RELU]*(L-1)->LINEAR->SIGMOID.\n",
"    Returns: parameters, costs\n",
"    \"\"\"\n",
"    np.random.seed(1)\n",
"    costs = []\n",
"    # Parameters initialization.\n",
"    #(\u2248 1 line of code)\n",
"    # parameters = ...\n",
"    # YOUR CODE STARTS HERE\n",
"    parameters = initialize_parameters_deep(layers_dims)\n",
"    \n",
"    # YOUR CODE ENDS HERE\n",
"    for i in range(0, num_iterations):\n",
"        # Forward propagation: [LINEAR -> RELU]*(L-1) -> LINEAR -> SIGMOID.\n",
"        #(\u2248 1 line of code)\n",
"        # AL, caches = ...\n",
"        # YOUR CODE STARTS HERE\n",
"        AL, caches = L_model_forward(X, parameters)\n",
"        \n",
"        # YOUR CODE ENDS HERE\n",
"        # Compute cost.\n",
"        #(\u2248 1 line of code)\n",
"        # cost = ...\n",
"        # YOUR CODE STARTS HERE\n",
"        cost = compute_cost(AL, Y)\n",
"        \n",
"        # YOUR CODE ENDS HERE\n",
"        # Backward propagation.\n",
"        #(\u2248 1 line of code)\n",
"        # grads = ...    \n",
"        # YOUR CODE STARTS HERE\n",
"        grads = L_model_backward(AL, Y, caches)\n",
"        \n",
"        # YOUR CODE ENDS HERE\n",
"        # Update parameters.\n",
"        #(\u2248 1 line of code)\n",
"        # parameters = ...\n",
"        # YOUR CODE STARTS HERE\n",
"        parameters = update_parameters(parameters, grads, learning_rate)\n",
"        \n",
"        # YOUR CODE ENDS HERE\n",
"        if print_cost and (i % 100 == 0 or i == num_iterations - 1):\n",
"            print(\"Cost after iteration {}: {}\".format(i, np.squeeze(cost)))\n",
"        if i % 100 == 0:\n",
"            costs.append(cost)\n",
"    return parameters, costs"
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
print("\nW4A2 saved successfully.")
