import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Building_a_Recurrent_Neural_Network_Step_by_Step.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex1 rnn_cell_forward
    ('Ex1 a_next = tanh(Waa*a_prev + Wax*xt + ba)',  "a_next = np.tanh(np.dot(Waa, a_prev) + np.dot(Wax, xt) + ba)"),
    ('Ex1 yt_pred = softmax(Wya*a_next + by)',        "yt_pred = softmax(np.dot(Wya, a_next) + by)"),
    ('Ex1 cache tuple',                               "cache = (a_next, a_prev, xt, parameters)"),
    # Ex2 rnn_forward
    ('Ex2 a = zeros (n_a,m,T_x)',                    "a = np.zeros((n_a, m, T_x))"),
    ('Ex2 y_pred = zeros (n_y,m,T_x)',               "y_pred = np.zeros((n_y, m, T_x))"),
    ('Ex2 a_next = a0 init',                         "a_next = a0"),
    ('Ex2 rnn_cell_forward call',                    "a_next, yt_pred, cache = rnn_cell_forward(x[:,:,t], a_next, parameters)"),
    ('Ex2 a[:,:,t] = a_next',                        "a[:,:,t] = a_next"),
    ('Ex2 y_pred[:,:,t] = yt_pred',                  "y_pred[:,:,t] = yt_pred"),
    ('Ex2 caches.append(cache)',                      "caches.append(cache)"),
    # Ex3 lstm_cell_forward
    ('Ex3 concat = concatenate([a_prev, xt])',        "concat = np.concatenate((a_prev, xt), axis=0)"),
    ('Ex3 ft = sigmoid forget gate',                 "ft = sigmoid(np.dot(Wf, concat) + bf)"),
    ('Ex3 it = sigmoid update gate',                 "it = sigmoid(np.dot(Wi, concat) + bi)"),
    ('Ex3 cct = tanh candidate',                     "cct = np.tanh(np.dot(Wc, concat) + bc)"),
    ('Ex3 c_next = ft*c_prev + it*cct',              "c_next = ft * c_prev + it * cct"),
    ('Ex3 ot = sigmoid output gate',                 "ot = sigmoid(np.dot(Wo, concat) + bo)"),
    ('Ex3 a_next = ot*tanh(c_next)',                 "a_next = ot * np.tanh(c_next)"),
    ('Ex3 yt_pred = softmax(Wy*a_next + by)',         "yt_pred = softmax(np.dot(Wy, a_next) + by)"),
    # Ex4 lstm_forward
    ('Ex4 n_x,m,T_x = x.shape',                     "n_x, m, T_x = x.shape"),
    ('Ex4 n_y,n_a = Wy.shape',                       "n_y, n_a = Wy.shape"),
    ('Ex4 a=zeros (n_a,m,T_x)',                      "a = np.zeros((n_a, m, T_x))"),
    ('Ex4 c=zeros (n_a,m,T_x)',                      "c = np.zeros((n_a, m, T_x))"),
    ('Ex4 y=zeros (n_y,m,T_x)',                      "y = np.zeros((n_y, m, T_x))"),
    ('Ex4 a_next = a0',                              "a_next = a0"),
    ('Ex4 c_next = zeros (n_a,m)',                   "c_next = np.zeros((n_a, m))"),
    ('Ex4 lstm_cell_forward call',                   "a_next, c_next, yt, cache = lstm_cell_forward(xt, a_next, c_next, parameters)"),
    ('Ex4 a[:,:,t] = a_next',                        "a[:,:,t] = a_next"),
    ('Ex4 c[:,:,t] = c_next',                        "c[:,:,t]  = c_next"),
    ('Ex4 y[:,:,t] = yt',                            "y[:,:,t] = yt"),
    ('Ex4 caches.append(cache)',                      "caches.append(cache)"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
