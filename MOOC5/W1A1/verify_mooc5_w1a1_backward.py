import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Building_a_Recurrent_Neural_Network_Step_by_Step.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex5 rnn_cell_backward
    ('Ex5 dtanh = da_next*(1-a_next^2)',      "dtanh = da_next * (1 - a_next ** 2)"),
    ('Ex5 dxt = Wax.T * dtanh',               "dxt = np.dot(Wax.T, dtanh)"),
    ('Ex5 dWax = dtanh * xt.T',               "dWax = np.dot(dtanh, xt.T)"),
    ('Ex5 da_prev = Waa.T * dtanh',           "da_prev = np.dot(Waa.T, dtanh)"),
    ('Ex5 dWaa = dtanh * a_prev.T',           "dWaa = np.dot(dtanh, a_prev.T)"),
    ('Ex5 dba = sum(dtanh keepdims)',         "dba = np.sum(dtanh, axis=1, keepdims=True)"),
    # Ex6 rnn_backward
    ('Ex6 dx = zeros (n_x,m,T_x)',           "dx = np.zeros((n_x, m, T_x))"),
    ('Ex6 rnn_cell_backward call + prevt',    "gradients = rnn_cell_backward(da[:, :, t] + da_prevt, caches[t])"),
    ('Ex6 dx[:,:,t] = dxt',                  "dx[:, :, t] = dxt"),
    ('Ex6 dWax += dWaxt',                    "dWax += dWaxt"),
    ('Ex6 da0 = da_prevt',                   "da0 = da_prevt"),
    # Ex7 lstm_cell_backward
    ('Ex7 dot (output gate deriv)',          "dot  = da_next * np.tanh(c_next) * ot * (1 - ot)"),
    ('Ex7 dcct candidate deriv',             "dcct = (dc_next * it + ot * (1 - np.tanh(c_next)**2) * it * da_next) * (1 - cct**2)"),
    ('Ex7 dit update gate deriv',            "dit  = (dc_next * cct + ot * (1 - np.tanh(c_next)**2) * cct * da_next) * it * (1 - it)"),
    ('Ex7 dft forget gate deriv',            "dft  = (dc_next * c_prev + ot * (1 - np.tanh(c_next)**2) * c_prev * da_next) * ft * (1 - ft)"),
    ('Ex7 dWf = dft * concat.T',             "dWf = np.dot(dft, concat.T)"),
    ('Ex7 dbf = sum(dft keepdims)',          "dbf = np.sum(dft, axis=1, keepdims=True)"),
    ('Ex7 da_prev eq19',                     "da_prev = np.dot(Wf[:, :n_a].T, dft) + np.dot(Wi[:, :n_a].T, dit) + np.dot(Wc[:, :n_a].T, dcct) + np.dot(Wo[:, :n_a].T, dot)"),
    ('Ex7 dc_prev eq20',                     "dc_prev = dc_next * ft + ot * (1 - np.tanh(c_next)**2) * ft * da_next"),
    ('Ex7 dxt eq21',                         "dxt     = np.dot(Wf[:, n_a:].T, dft) + np.dot(Wi[:, n_a:].T, dit) + np.dot(Wc[:, n_a:].T, dcct) + np.dot(Wo[:, n_a:].T, dot)"),
    # Ex8 lstm_backward
    ('Ex8 dx zeros (n_x,m,T_x)',            "dx     = np.zeros((n_x, m, T_x))"),
    ('Ex8 lstm_cell_backward call + prevt', "gradients = lstm_cell_backward(da[:, :, t] + da_prevt, dc_prevt, caches[t])"),
    ('Ex8 da_prevt from gradients',         "da_prevt = gradients[\"da_prev\"]"),
    ('Ex8 dc_prevt from gradients',         "dc_prevt = gradients[\"dc_prev\"]"),
    ('Ex8 dx[:,:,t] = dxt',                "dx[:,:,t] = gradients[\"dxt\"]"),
    ('Ex8 dWf +=',                          "dWf += gradients[\"dWf\"]"),
    ('Ex8 da0 = da_prevt',                 "da0 = da_prevt"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
