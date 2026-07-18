import json, sys
sys.stdout.reconfigure(encoding='utf-8')
nb_path = r"e:\SU26\DPL302m\Cousera\W2A2\Logistic_Regression_with_a_Neural_Network_mindset.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

checks = {
    "Ex1 - m_train": "m_train = train_set_x_orig.shape[0]",
    "Ex2 - flatten": "train_set_x_flatten = train_set_x_orig.reshape(train_set_x_orig.shape[0], -1).T",
    "Ex3 - sigmoid": "s = 1 / (1 + np.exp(-z))",
    "Ex4 - init zeros": "w = np.zeros((dim, 1))",
    "Ex5 - propagate A": "A = sigmoid(np.dot(w.T, X) + b)",
    "Ex5 - propagate cost": "cost = (-1 / m)",
    "Ex5 - propagate dw": "dw = (1 / m) * np.dot(X, (A - Y).T)",
    "Ex6 - optimize grads": "grads, cost = propagate(w, b, X, Y)",
    "Ex6 - optimize update w": "w = w - learning_rate * dw",
    "Ex7 - predict A": "A = sigmoid(np.dot(w.T, X) + b)",
    "Ex7 - predict if": "if A[0, i] > 0.5:",
    "Ex8 - model init": "w, b = initialize_with_zeros(X_train.shape[0])",
    "Ex8 - model optimize": "params, grads, costs = optimize(",
    "Ex8 - model predict": "Y_prediction_test = predict(w, b, X_test)",
}

all_src = ""
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        all_src += "".join(cell["source"]) + "\n"

for name, snippet in checks.items():
    status = "OK" if snippet in all_src else "MISSING"
    print(f"[{status}] {name}")
