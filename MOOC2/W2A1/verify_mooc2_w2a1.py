import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('Optimization_methods.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

checks = [
    ('Ex1 GD update W',      'learning_rate * grads'),
    ('Ex2 mini-batch loop',  'k * mini_batch_size'),
    ('Ex2 last batch',       'num_complete_minibatches * mini_batch_size'),
    ('Ex3 velocity zeros',   'zeros_like'),
    ('Ex4 momentum vdW',     'beta * v'),
    ('Ex4 momentum update',  'learning_rate * v'),
    ('Ex6 adam vdW',         'beta1 * v'),
    ('Ex6 bias correct v',   '1 - beta1 ** t'),
    ('Ex6 adam sdW',         'beta2 * s'),
    ('Ex6 bias correct s',   '1 - beta2 ** t'),
    ('Ex6 adam update W',    'np.sqrt(s_corrected'),
    ('Ex7 update_lr',        '1 + decay_rate * epoch_num'),
    ('Ex8 schedule_lr',      'np.floor(epoch_num / time_interval)'),
]
all_ok = True
for name, snippet in checks:
    found = snippet in src
    status = 'OK' if found else 'MISS'
    print(f'  [{status}] {name}')
    if not found:
        all_ok = False
print(f'=> All passed: {all_ok}')
