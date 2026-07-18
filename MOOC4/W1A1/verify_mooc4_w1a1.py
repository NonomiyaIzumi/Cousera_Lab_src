import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Convolution_model_Step_by_Step_v1.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    # Ex1 zero_pad
    ('Ex1 zero_pad np.pad',         "np.pad(X, ((0, 0), (pad, pad), (pad, pad), (0, 0))"),
    # Ex2 conv_single_step
    ('Ex2 element-wise mult',       "np.multiply(a_slice_prev, W)"),
    ('Ex2 sum',                     "Z = np.sum(s)"),
    ('Ex2 add bias float',          "Z = Z + float(b)"),
    # Ex3 conv_forward
    ('Ex3 output dims formula',     "int((n_H_prev - f + 2 * pad) / stride) + 1"),
    ('Ex3 zero_pad call',           "A_prev_pad = zero_pad(A_prev, pad)"),
    ('Ex3 4 for loops',             "for i in range(m)"),
    ('Ex3 slice extraction',        "a_slice_prev = a_prev_pad[vert_start:vert_end, horiz_start:horiz_end, :]"),
    ('Ex3 conv_single_step call',   "Z[i, h, w, c] = conv_single_step(a_slice_prev, weights, biases)"),
    # Ex4 pool_forward
    ('Ex4 max pool',                "A[i, h, w, c] = np.max(a_prev_slice)"),
    ('Ex4 avg pool',                "A[i, h, w, c] = np.mean(a_prev_slice)"),
    # Ex5 conv_backward (optional)
    ('Ex5 dA_prev update',          "da_prev_pad[vert_start:vert_end, horiz_start:horiz_end, :] += W[:,:,:,c] * dZ[i, h, w, c]"),
    ('Ex5 dW update',               "dW[:,:,:,c] += a_slice * dZ[i, h, w, c]"),
    ('Ex5 db update',               "db[:,:,:,c] += dZ[i, h, w, c]"),
    ('Ex5 unpad',                   "dA_prev[i, :, :, :] = da_prev_pad[pad:-pad, pad:-pad, :]"),
    # Ex6 create_mask_from_window (optional)
    ('Ex6 mask from window',        "mask = (x == np.max(x))"),
    # Ex7 distribute_value (optional)
    ('Ex7 average calc',            "average = dz / (n_H * n_W)"),
    ('Ex7 ones matrix',             "a = np.ones(shape) * average"),
    # Ex8 pool_backward (optional)
    ('Ex8 max mode mask',           "mask = create_mask_from_window(a_prev_slice)"),
    ('Ex8 avg mode distribute',     "dA_prev[i, vert_start:vert_end, horiz_start:horiz_end, c] += distribute_value(da, shape)"),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
