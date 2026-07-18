import json

nb_path = r"e:\SU26\DPL302m\Cousera\W2A1\Python_Basics_with_Numpy.ipynb"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Solutions for each graded function
solutions = {
    "basic_sigmoid": [
        "import math\n",
        "from public_tests import *\n",
        "\n",
        "# GRADED FUNCTION: basic_sigmoid\n",
        "\n",
        "def basic_sigmoid(x):\n",
        "    \"\"\"\n",
        "    Compute sigmoid of x.\n",
        "\n",
        "    Arguments:\n",
        "    x -- A scalar\n",
        "\n",
        "    Return:\n",
        "    s -- sigmoid(x)\n",
        "    \"\"\"\n",
        "    # (\u2248 1 line of code)\n",
        "    # s = \n",
        "    # YOUR CODE STARTS HERE\n",
        "    s = 1 / (1 + math.exp(-x))\n",
        "    \n",
        "    # YOUR CODE ENDS HERE\n",
        "    \n",
        "    return s"
    ],
    "sigmoid": [
        "# GRADED FUNCTION: sigmoid\n",
        "\n",
        "def sigmoid(x):\n",
        "    \"\"\"\n",
        "    Compute the sigmoid of x\n",
        "\n",
        "    Arguments:\n",
        "    x -- A scalar or numpy array of any size\n",
        "\n",
        "    Return:\n",
        "    s -- sigmoid(x)\n",
        "    \"\"\"\n",
        "    \n",
        "    # (\u2248 1 line of code)\n",
        "    # s = \n",
        "    # YOUR CODE STARTS HERE\n",
        "    s = 1 / (1 + np.exp(-x))\n",
        "    \n",
        "    # YOUR CODE ENDS HERE\n",
        "    \n",
        "    return s"
    ],
    "sigmoid_derivative": [
        "# GRADED FUNCTION: sigmoid_derivative\n",
        "\n",
        "def sigmoid_derivative(x):\n",
        "    \"\"\"\n",
        "    Compute the gradient (also called the slope or derivative) of the sigmoid function with respect to its input x.\n",
        "    You can store the output of the sigmoid function into variables and then use it to calculate the gradient.\n",
        "    \n",
        "    Arguments:\n",
        "    x -- A scalar or numpy array\n",
        "\n",
        "    Return:\n",
        "    ds -- Your computed gradient.\n",
        "    \"\"\"\n",
        "    \n",
        "    #(\u2248 2 lines of code)\n",
        "    # s = \n",
        "    # ds = \n",
        "    # YOUR CODE STARTS HERE\n",
        "    s = 1 / (1 + np.exp(-x))\n",
        "    ds = s * (1 - s)\n",
        "    \n",
        "    # YOUR CODE ENDS HERE\n",
        "    \n",
        "    return ds"
    ],
    "image2vector": [
        "# GRADED FUNCTION:image2vector\n",
        "\n",
        "def image2vector(image):\n",
        "    \"\"\"\n",
        "    Argument:\n",
        "    image -- a numpy array of shape (length, height, depth)\n",
        "    \n",
        "    Returns:\n",
        "    v -- a vector of shape (length*height*depth, 1)\n",
        "    \"\"\"\n",
        "    \n",
        "    # (\u2248 1 line of code)\n",
        "    # v =\n",
        "    # YOUR CODE STARTS HERE\n",
        "    v = image.reshape(image.shape[0] * image.shape[1] * image.shape[2], 1)\n",
        "    \n",
        "    # YOUR CODE ENDS HERE\n",
        "    \n",
        "    return v"
    ],
    "normalize_rows": [
        "# GRADED FUNCTION: normalize_rows\n",
        "\n",
        "def normalize_rows(x):\n",
        "    \"\"\"\n",
        "    Implement a function that normalizes each row of the matrix x (to have unit length).\n",
        "    \n",
        "    Argument:\n",
        "    x -- A numpy matrix of shape (n, m)\n",
        "    \n",
        "    Returns:\n",
        "    x -- The normalized (by row) numpy matrix. You are allowed to modify x.\n",
        "    \"\"\"\n",
        "    \n",
        "    #(\u2248 2 lines of code)\n",
        "    # Compute x_norm as the norm 2 of x. Use np.linalg.norm(..., ord = 2, axis = ..., keepdims = True)\n",
        "    # x_norm =\n",
        "    # Divide x by its norm.\n",
        "    # x =\n",
        "    # YOUR CODE STARTS HERE\n",
        "    x_norm = np.linalg.norm(x, ord=2, axis=1, keepdims=True)\n",
        "    x = x / x_norm\n",
        "    \n",
        "    # YOUR CODE ENDS HERE\n",
        "\n",
        "    return x"
    ],
    "softmax": [
        "# GRADED FUNCTION: softmax\n",
        "\n",
        "def softmax(x):\n",
        "    \"\"\"Calculates the softmax for each row of the input x.\n",
        "\n",
        "    Your code should work for a row vector and also for matrices of shape (m,n).\n",
        "\n",
        "    Argument:\n",
        "    x -- A numpy matrix of shape (m,n)\n",
        "\n",
        "    Returns:\n",
        "    s -- A numpy matrix equal to the softmax of x, of shape (m,n)\n",
        "    \"\"\"\n",
        "    \n",
        "    #(\u2248 3 lines of code)\n",
        "    # Apply exp() element-wise to x. Use np.exp(...).\n",
        "    # x_exp = ...\n",
        "\n",
        "    # Create a vector x_sum that sums each row of x_exp. Use np.sum(..., axis = 1, keepdims = True).\n",
        "    # x_sum = ...\n",
        "    \n",
        "    # Compute softmax(x) by dividing x_exp by x_sum. It should automatically use numpy broadcasting.\n",
        "    # s = ...\n",
        "    \n",
        "    # YOUR CODE STARTS HERE\n",
        "    x_exp = np.exp(x)\n",
        "    x_sum = np.sum(x_exp, axis=1, keepdims=True)\n",
        "    s = x_exp / x_sum\n",
        "    \n",
        "    # YOUR CODE ENDS HERE\n",
        "    \n",
        "    return s"
    ],
    "L1": [
        "# GRADED FUNCTION: L1\n",
        "\n",
        "def L1(yhat, y):\n",
        "    \"\"\"\n",
        "    Arguments:\n",
        "    yhat -- vector of size m (predicted labels)\n",
        "    y -- vector of size m (true labels)\n",
        "    \n",
        "    Returns:\n",
        "    loss -- the value of the L1 loss function defined above\n",
        "    \"\"\"\n",
        "    \n",
        "    #(\u2248 1 line of code)\n",
        "    # loss = \n",
        "    # YOUR CODE STARTS HERE\n",
        "    loss = np.sum(np.abs(y - yhat))\n",
        "    \n",
        "    # YOUR CODE ENDS HERE\n",
        "    \n",
        "    return loss"
    ],
    "L2": [
        "# GRADED FUNCTION: L2\n",
        "\n",
        "def L2(yhat, y):\n",
        "    \"\"\"\n",
        "    Arguments:\n",
        "    yhat -- vector of size m (predicted labels)\n",
        "    y -- vector of size m (true labels)\n",
        "    \n",
        "    Returns:\n",
        "    loss -- the value of the L2 loss function defined above\n",
        "    \"\"\"\n",
        "    \n",
        "    #(\u2248 1 line of code)\n",
        "    # loss = ...\n",
        "    # YOUR CODE STARTS HERE\n",
        "    loss = np.dot(y - yhat, y - yhat)\n",
        "    \n",
        "    # YOUR CODE ENDS HERE\n",
        "    \n",
        "    return loss"
    ]
}

# Map function names to their solution source lines
func_to_solution = {
    "# GRADED FUNCTION: basic_sigmoid": solutions["basic_sigmoid"],
    "# GRADED FUNCTION: sigmoid\n": solutions["sigmoid"],
    "# GRADED FUNCTION: sigmoid_derivative": solutions["sigmoid_derivative"],
    "# GRADED FUNCTION:image2vector": solutions["image2vector"],
    "# GRADED FUNCTION: normalize_rows": solutions["normalize_rows"],
    "# GRADED FUNCTION: softmax": solutions["softmax"],
    "# GRADED FUNCTION: L1": solutions["L1"],
    "# GRADED FUNCTION: L2": solutions["L2"],
}

def replace_cell(source_lines, new_lines):
    return new_lines

changed = 0
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        source = cell["source"]
        for key, new_source in func_to_solution.items():
            # Check if this cell contains the marker
            full_source = "".join(source)
            if key in full_source:
                cell["source"] = new_source
                changed += 1
                print(f"Replaced cell for: {key.strip()}")
                break

print(f"\nTotal cells replaced: {changed}")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Notebook saved successfully.")
