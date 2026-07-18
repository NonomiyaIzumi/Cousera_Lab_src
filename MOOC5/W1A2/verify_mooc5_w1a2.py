import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Dinosaurus_Island_Character_level_language_model.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex1 clip
    ('Ex1 for loop [dWax,dWaa,dWya,db,dby]',  "for gradient in [dWax, dWaa, dWya, db, dby]:"),
    ('Ex1 np.clip in-place out=gradient',       "np.clip(gradient, -maxValue, maxValue, out=gradient)"),
    # Ex2 sample
    ('Ex2 x = zeros (vocab_size,1)',            "x = np.zeros((vocab_size, 1))"),
    ('Ex2 a_prev = zeros (n_a,1)',              "a_prev = np.zeros((n_a, 1))"),
    ('Ex2 idx = -1 init',                       "idx = -1"),
    ('Ex2 a = tanh forward',                    "a = np.tanh(np.dot(Wax, x) + np.dot(Waa, a_prev) + b)"),
    ('Ex2 z = Wya*a + by',                      "z = np.dot(Wya, a) + by"),
    ('Ex2 y = softmax(z)',                      "y = softmax(z)"),
    ('Ex2 idx = np.random.choice',              "idx = np.random.choice(range(len(y.ravel())), p=y.ravel())"),
    ('Ex2 x = zeros reset',                    "x = np.zeros((vocab_size, 1))"),
    ('Ex2 x[idx] = 1 one-hot',                 "x[idx] = 1"),
    ('Ex2 a_prev = a update',                  "a_prev = a"),
    # Ex3 optimize
    ('Ex3 rnn_forward call',                   "loss, cache = rnn_forward(X, Y, a_prev, parameters)"),
    ('Ex3 rnn_backward call',                  "gradients, a = rnn_backward(X, Y, parameters, cache)"),
    ('Ex3 clip gradients maxValue=5',          "gradients = clip(gradients, 5)"),
    ('Ex3 update_parameters call',             "parameters = update_parameters(parameters, gradients, learning_rate)"),
    # Ex4 model
    ('Ex4 idx = j % len(examples)',            "idx = j % len(examples)"),
    ('Ex4 single_example = examples[idx]',     "single_example = examples[idx]"),
    ('Ex4 single_example_chars list comp',     "single_example_chars = [c for c in single_example]"),
    ('Ex4 single_example_ix list comp',        "single_example_ix = [char_to_ix[c] for c in single_example_chars]"),
    ('Ex4 X = [None] + ix',                   "X = [None] + single_example_ix"),
    ('Ex4 ix_newline = char_to_ix newline',   "ix_newline = char_to_ix['\\n']"),
    ('Ex4 Y = ix + [ix_newline]',             "Y = single_example_ix + [ix_newline]"),
    ('Ex4 optimize call lr=0.01',             "curr_loss, gradients, a_prev = optimize(X, Y, a_prev, parameters, learning_rate=0.01)"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
