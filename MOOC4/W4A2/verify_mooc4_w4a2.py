import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Art_Generation_with_Neural_Style_Transfer.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex1 compute_content_cost
    ('Ex1 get_shape n_H,n_W,n_C',           "_, n_H, n_W, n_C = a_G.get_shape().as_list()"),
    ('Ex1 reshape a_C_unrolled',             "a_C_unrolled = tf.reshape(a_C, shape=[1, n_H * n_W, n_C])"),
    ('Ex1 reshape a_G_unrolled',             "a_G_unrolled = tf.reshape(a_G, shape=[1, n_H * n_W, n_C])"),
    ('Ex1 J_content formula',               "J_content = tf.reduce_sum(tf.square(tf.subtract(a_C_unrolled, a_G_unrolled))) / (4 * n_H * n_W * n_C)"),
    # Ex2 gram_matrix
    ('Ex2 GA = A * A^T',                    "GA = tf.matmul(A, tf.transpose(A))"),
    # Ex3 compute_layer_style_cost
    ('Ex3 get_shape n_H,n_W,n_C',           "_, n_H, n_W, n_C = a_G.get_shape().as_list()"),
    ('Ex3 reshape a_S transpose+reshape',   "a_S = tf.reshape(tf.transpose(a_S, perm=[0, 3, 1, 2]), shape=[n_C, n_H * n_W])"),
    ('Ex3 reshape a_G transpose+reshape',   "a_G = tf.reshape(tf.transpose(a_G, perm=[0, 3, 1, 2]), shape=[n_C, n_H * n_W])"),
    ('Ex3 GS = gram_matrix(a_S)',           "GS = gram_matrix(a_S)"),
    ('Ex3 GG = gram_matrix(a_G)',           "GG = gram_matrix(a_G)"),
    ('Ex3 J_style_layer formula',           "J_style_layer = tf.reduce_sum(tf.square(tf.subtract(GS, GG))) / (4 * (n_C ** 2) * ((n_H * n_W) ** 2))"),
    # Ex5 total_cost (Ex4 in notebook)
    ('Ex5 J = alpha*J_content + beta*J_style', "J = alpha * J_content + beta * J_style"),
    # Ex6 train_step (Ex5 in notebook UNQ_C5)
    ('Ex6 a_G = vgg_model_outputs',         "a_G = vgg_model_outputs(generated_image)"),
    ('Ex6 J_style = compute_style_cost',    "J_style = compute_style_cost(a_S, a_G)"),
    ('Ex6 J_content = compute_content_cost',"J_content = compute_content_cost(a_C, a_G)"),
    ('Ex6 J = total_cost alpha=10 beta=40', "J = total_cost(J_content, J_style, alpha=10, beta=40)"),
    ('Ex6 tape.gradient J generated_image', "grad = tape.gradient(J, generated_image)"),
    ('Ex6 apply_gradients',                 "optimizer.apply_gradients([(grad, generated_image)])"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
