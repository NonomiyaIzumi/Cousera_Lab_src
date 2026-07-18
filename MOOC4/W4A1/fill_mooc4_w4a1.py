import json

nb_path = r"e:\SU26\DPL302m\Cousera\MOOC4\W4A1\Face_Recognition.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

solutions = {

"# GRADED FUNCTION: triplet_loss": [
"# UNQ_C1(UNIQUE CELL IDENTIFIER, DO NOT EDIT)\n",
"# GRADED FUNCTION: triplet_loss\n",
"\n",
"def triplet_loss(y_true, y_pred, alpha = 0.2):\n",
"    \"\"\"\n",
"    Implementation of the triplet loss as defined by formula (3)\n",
"    Arguments:\n",
"        y_true -- true labels (not used)\n",
"        y_pred -- list: [anchor (None,128), positive (None,128), negative (None,128)]\n",
"    Returns:\n",
"        loss -- scalar\n",
"    \"\"\"\n",
"    \n",
"    anchor, positive, negative = y_pred[0], y_pred[1], y_pred[2]\n",
"    \n",
"    ### START CODE HERE\n",
"    # Step 1: Compute the (encoding) distance between the anchor and the positive\n",
"    pos_dist = tf.reduce_sum(tf.square(tf.subtract(anchor, positive)), axis=-1)\n",
"    # Step 2: Compute the (encoding) distance between the anchor and the negative\n",
"    neg_dist = tf.reduce_sum(tf.square(tf.subtract(anchor, negative)), axis=-1)\n",
"    # Step 3: subtract the two previous distances and add alpha.\n",
"    basic_loss = tf.add(tf.subtract(pos_dist, neg_dist), alpha)\n",
"    # Step 4: Take the maximum of basic_loss and 0.0. Sum over the training examples.\n",
"    loss = tf.reduce_sum(tf.maximum(basic_loss, 0.0))\n",
"    ### END CODE HERE\n",
"    \n",
"    return loss"
],

"# GRADED FUNCTION: verify": [
"# UNQ_C2(UNIQUE CELL IDENTIFIER, DO NOT EDIT)\n",
"# GRADED FUNCTION: verify\n",
"\n",
"def verify(image_path, identity, database, model):\n",
"    \"\"\"\n",
"    Function that verifies if the person on the \"image_path\" image is \"identity\".\n",
"    Returns: dist, door_open\n",
"    \"\"\"\n",
"    ### START CODE HERE\n",
"    # Step 1: Compute the encoding for the image.\n",
"    encoding = img_to_encoding(image_path, model)\n",
"    # Step 2: Compute distance with identity's image\n",
"    dist = np.linalg.norm(encoding - database[identity])\n",
"    # Step 3: Open the door if dist < 0.7, else don't open\n",
"    if dist < 0.7:\n",
"        print(\"It's \" + str(identity) + \", welcome in!\")\n",
"        door_open = True\n",
"    else:\n",
"        print(\"It's not \" + str(identity) + \", please go away\")\n",
"        door_open = False\n",
"    ### END CODE HERE        \n",
"    return dist, door_open"
],

"# GRADED FUNCTION: who_is_it": [
"# UNQ_C3(UNIQUE CELL IDENTIFIER, DO NOT EDIT)\n",
"# GRADED FUNCTION: who_is_it\n",
"\n",
"def who_is_it(image_path, database, model):\n",
"    \"\"\"\n",
"    Implements face recognition by finding who is the person on the image_path image.\n",
"    Returns: min_dist, identity\n",
"    \"\"\"\n",
"    \n",
"    ### START CODE HERE\n",
"\n",
"    ## Step 1: Compute the target \"encoding\" for the image.\n",
"    encoding = img_to_encoding(image_path, model)\n",
"    \n",
"    ## Step 2: Find the closest encoding ##\n",
"    \n",
"    # Initialize \"min_dist\" to a large value, say 100\n",
"    min_dist = 100\n",
"    \n",
"    # Loop over the database dictionary's names and encodings.\n",
"    for (name, db_enc) in database.items():\n",
"        \n",
"        # Compute L2 distance between the target \"encoding\" and the current db_enc\n",
"        dist = np.linalg.norm(encoding - db_enc)\n",
"\n",
"        # If this distance is less than the min_dist, then set min_dist to dist, and identity to name.\n",
"        if dist < min_dist:\n",
"            min_dist = dist\n",
"            identity = name\n",
"    ### END CODE HERE\n",
"    \n",
"    if min_dist > 0.7:\n",
"        print(\"Not in the database.\")\n",
"    else:\n",
"        print (\"it's \" + str(identity) + \", the distance is \" + str(min_dist))\n",
"        \n",
"    return min_dist, identity"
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
print("\nMOOC4/W4A1 Face_Recognition.ipynb saved successfully.")
