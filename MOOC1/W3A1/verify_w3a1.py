import json, sys
sys.stdout.reconfigure(encoding='utf-8')
nb_path = r"e:\SU26\DPL302m\Cousera\W3A1\Planar_data_classification_with_one_hidden_layer.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

checks = {
    "Ex1 - shape_X":       "shape_X = X.shape",
    "Ex1 - m":             "m = X.shape[1]",
    "Ex2 - layer_sizes n_x": "n_x = X.shape[0]",
    "Ex2 - n_h=4":         "n_h = 4",
    "Ex2 - n_y":           "n_y = Y.shape[0]",
    "Ex3 - W1":            "W1 = np.random.randn(n_h, n_x) * 0.01",
    "Ex3 - b1":            "b1 = np.zeros((n_h, 1))",
    "Ex3 - W2":            "W2 = np.random.randn(n_y, n_h) * 0.01",
    "Ex3 - b2":            "b2 = np.zeros((n_y, 1))",
    "Ex4 - Z1":            "Z1 = np.dot(W1, X) + b1",
    "Ex4 - A1=tanh":       "A1 = np.tanh(Z1)",
    "Ex4 - Z2":            "Z2 = np.dot(W2, A1) + b2",
    "Ex4 - A2=sigmoid":    "A2 = sigmoid(Z2)",
    "Ex5 - logprobs":      "logprobs = np.multiply(np.log(A2), Y)",
    "Ex5 - cost":          "cost = -np.sum(logprobs) / m",
    "Ex6 - dZ2":           "dZ2 = A2 - Y",
    "Ex6 - dW2":           "dW2 = (1 / m) * np.dot(dZ2, A1.T)",
    "Ex6 - dZ1":           "dZ1 = np.dot(W2.T, dZ2) * (1 - np.power(A1, 2))",
    "Ex6 - dW1":           "dW1 = (1 / m) * np.dot(dZ1, X.T)",
    "Ex7 - W1 deepcopy":   "W1 = copy.deepcopy(parameters[\"W1\"])",
    "Ex7 - update W1":     "W1 = W1 - learning_rate * dW1",
    "Ex8 - init params":   "parameters = initialize_parameters(n_x, n_h, n_y)",
    "Ex8 - fwd prop":      "A2, cache = forward_propagation(X, parameters)",
    "Ex8 - cost":          "cost = compute_cost(A2, Y)",
    "Ex8 - bwd prop":      "grads = backward_propagation(parameters, cache, X, Y)",
    "Ex8 - update params": "parameters = update_parameters(parameters, grads)",
    "Ex9 - predict fwd":   "A2, cache = forward_propagation(X, parameters)",
    "Ex9 - threshold":     "predictions = (A2 > 0.5)",
}

all_src = ""
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        all_src += "".join(cell["source"]) + "\n"

ok = all([v in all_src for v in checks.values()])
for name, snippet in checks.items():
    status = "OK" if snippet in all_src else "MISSING"
    print(f"[{status}] {name}")

print(f"\nAll checks passed: {ok}")
