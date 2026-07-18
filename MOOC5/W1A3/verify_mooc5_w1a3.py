import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Improvise_a_Jazz_Solo_with_an_LSTM_Network_v4.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex1 djmodel
    ('Ex1 outputs = []',                         "outputs = []"),
    ('Ex1 for t in range(Tx)',                   "for t in range(Tx):"),
    ('Ex1 x = X[:,t,:] select timestep',         "x = X[:, t, :]"),
    ('Ex1 x = reshaper(x)',                      "x = reshaper(x)"),
    ('Ex1 _,a,c = LSTM_cell initial_state=[a,c]',"_, a, c = LSTM_cell(inputs=x, initial_state=[a, c])"),
    ('Ex1 out = densor(a)',                      "out = densor(a)"),
    ('Ex1 outputs.append(out)',                  "outputs.append(out)"),
    ('Ex1 Model inputs [X,a0,c0] outputs',       "model = Model(inputs=[X, a0, c0], outputs=outputs)"),
    # Ex2 music_inference_model
    ('Ex2 outputs = [] inference',               "outputs = []"),
    ('Ex2 for t in range(Ty)',                   "for t in range(Ty):"),
    ('Ex2 _,a,c = LSTM_cell inputs=x',          "_, a, c = LSTM_cell(inputs=x, initial_state=[a, c])"),
    ('Ex2 out = densor(a) inference',            "out = densor(a)"),
    ('Ex2 outputs.append(out) inference',        "outputs.append(out)"),
    ('Ex2 x = argmax(out) along last axis',      "x = tf.math.argmax(out, axis=-1)"),
    ('Ex2 x = tf.one_hot(x, n_values)',          "x = tf.one_hot(x, n_values)"),
    ('Ex2 x = RepeatVector(1)(x)',               "x = RepeatVector(1)(x)"),
    ('Ex2 inference_model = Model [x0,a0,c0]',  "inference_model = Model(inputs=[x0, a0, c0], outputs=outputs)"),
    # Ex3 predict_and_sample
    ('Ex3 pred = inference_model.predict',       "pred = inference_model.predict([x_initializer, a_initializer, c_initializer])"),
    ('Ex3 indices = np.argmax(pred, axis=-1)',   "indices = np.argmax(pred, axis=-1)"),
    ('Ex3 results = to_categorical(indices, n)', "results = to_categorical(indices, num_classes=n_values)"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
