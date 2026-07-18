import json

nb_path = r"e:\SU26\DPL302m\Cousera\MOOC5\W1A3\Improvise_a_Jazz_Solo_with_an_LSTM_Network_v4.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

solutions = {

"# GRADED FUNCTION: djmodel": [
"# UNQ_C1 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)\n",
"# GRADED FUNCTION: djmodel\n",
"\n",
"def djmodel(Tx, LSTM_cell, densor, reshaper):\n",
"    \"\"\"\n",
"    Implement the djmodel composed of Tx LSTM cells where each cell is responsible\n",
"    for learning the following note based on the previous note and context.\n",
"    Each cell has the following schema: \n",
"            [X_{t}, a_{t-1}, c0_{t-1}] -> RESHAPE() -> LSTM() -> DENSE()\n",
"    Returns: model -- a keras instance model with inputs [X, a0, c0]\n",
"    \"\"\"\n",
"    # Get the shape of input values\n",
"    n_values = densor.units\n",
"    \n",
"    # Get the number of the hidden state vector\n",
"    n_a = LSTM_cell.units\n",
"    \n",
"    # Define the input layer and specify the shape\n",
"    X = Input(shape=(Tx, n_values)) \n",
"    \n",
"    # Define the initial hidden state a0 and initial cell state c0\n",
"    a0 = Input(shape=(n_a,), name='a0')\n",
"    c0 = Input(shape=(n_a,), name='c0')\n",
"    a = a0\n",
"    c = c0\n",
"    ### START CODE HERE ### \n",
"    # Step 1: Create empty list to append the outputs while you iterate\n",
"    outputs = []\n",
"    \n",
"    # Step 2: Loop over tx\n",
"    for t in range(Tx):\n",
"        \n",
"        # Step 2.A: select the \"t\"th time step vector from X.\n",
"        x = X[:, t, :]\n",
"        # Step 2.B: Use reshaper to reshape x to be (1, n_values)\n",
"        x = reshaper(x)\n",
"        # Step 2.C: Perform one step of the LSTM_cell\n",
"        _, a, c = LSTM_cell(inputs=x, initial_state=[a, c])\n",
"        # Step 2.D: Apply densor to the hidden state output of LSTM_Cell\n",
"        out = densor(a)\n",
"        # Step 2.E: append the output to \"outputs\"\n",
"        outputs.append(out)\n",
"        \n",
"    # Step 3: Create model instance\n",
"    model = Model(inputs=[X, a0, c0], outputs=outputs)\n",
"    \n",
"    ### END CODE HERE ###\n",
"    \n",
"    return model"
],

"# GRADED FUNCTION: music_inference_model": [
"# UNQ_C2 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)\n",
"# GRADED FUNCTION: music_inference_model\n",
"\n",
"def music_inference_model(LSTM_cell, densor, Ty=100):\n",
"    \"\"\"\n",
"    Uses the trained \"LSTM_cell\" and \"densor\" from model() to generate a sequence of values.\n",
"    Returns: inference_model -- Keras model instance\n",
"    \"\"\"\n",
"    \n",
"    # Get the shape of input values\n",
"    n_values = densor.units\n",
"    # Get the number of the hidden state vector\n",
"    n_a = LSTM_cell.units\n",
"    \n",
"    # Define the input of your model with a shape \n",
"    x0 = Input(shape=(1, n_values))\n",
"    \n",
"    \n",
"    # Define s0, initial hidden state for the decoder LSTM\n",
"    a0 = Input(shape=(n_a,), name='a0')\n",
"    c0 = Input(shape=(n_a,), name='c0')\n",
"    a = a0\n",
"    c = c0\n",
"    x = x0\n",
"\n",
"    ### START CODE HERE ###\n",
"    # Step 1: Create an empty list of \"outputs\" to later store your predicted values\n",
"    outputs = []\n",
"    \n",
"    # Step 2: Loop over Ty and generate a value at every time step\n",
"    for t in range(Ty):\n",
"        # Step 2.A: Perform one step of LSTM_cell. Use \"x\", not \"x0\"\n",
"        _, a, c = LSTM_cell(inputs=x, initial_state=[a, c])\n",
"        \n",
"        # Step 2.B: Apply Dense layer to the hidden state output of the LSTM_cell\n",
"        out = densor(a)\n",
"        # Step 2.C: Append the prediction \"out\" to \"outputs\". out.shape = (None, 90)\n",
"        outputs.append(out)\n",
" \n",
"        # Step 2.D: \n",
"        # Select the next value according to \"out\",\n",
"        # Set \"x\" to be the one-hot representation of the selected value\n",
"        x = tf.math.argmax(out, axis=-1)\n",
"        x = tf.one_hot(x, n_values)\n",
"        # Step 2.E: \n",
"        # Use RepeatVector(1) to convert x into a tensor with shape=(None, 1, 90)\n",
"        x = RepeatVector(1)(x)\n",
"        \n",
"    # Step 3: Create model instance with the correct \"inputs\" and \"outputs\"\n",
"    inference_model = Model(inputs=[x0, a0, c0], outputs=outputs)\n",
"    \n",
"    ### END CODE HERE ###\n",
"    \n",
"    return inference_model"
],

"# GRADED FUNCTION: predict_and_sample": [
"# UNQ_C3 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)\n",
"# GRADED FUNCTION: predict_and_sample\n",
"\n",
"def predict_and_sample(inference_model, x_initializer = x_initializer, a_initializer = a_initializer, \n",
"                       c_initializer = c_initializer):\n",
"    \"\"\"\n",
"    Predicts the next value of values using the inference model.\n",
"    Returns: results (Ty,90), indices (Ty,1)\n",
"    \"\"\"\n",
"    \n",
"    n_values = x_initializer.shape[2]\n",
"    \n",
"    ### START CODE HERE ###\n",
"    # Step 1: Use your inference model to predict an output sequence given x_initializer, a_initializer and c_initializer.\n",
"    pred = inference_model.predict([x_initializer, a_initializer, c_initializer])\n",
"    # Step 2: Convert \"pred\" into an np.array() of indices with the maximum probabilities\n",
"    indices = np.argmax(pred, axis=-1)\n",
"    # Step 3: Convert indices to one-hot vectors, the shape of the results should be (Ty, n_values)\n",
"    results = to_categorical(indices, num_classes=n_values)\n",
"    ### END CODE HERE ###\n",
"    \n",
"    return results, indices"
],
}

for marker, new_source in solutions.items():
    found = False
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if marker in src:
                cell["source"] = new_source
                print(f"Replaced: {marker.strip()[:55]}")
                found = True
                break
    if not found:
        print(f"NOT FOUND: {marker.strip()[:55]}")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("\nMOOC5/W1A3 Improvise_a_Jazz_Solo saved successfully.")
