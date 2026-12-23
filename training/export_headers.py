# Author: Dr. M Faisal Siddiqui
# Writes the C headers used by the HLS test benches and the ZedBoard program:
#   weights.h       from weights_flat.npy (written by train.py)
#   mnist_test100.h from the first 100 MNIST test images (needs the MNIST idx files)
# Usage:  python export_headers.py weights_flat.npy [mnist_dir]
import sys
import numpy as np

w = np.load(sys.argv[1]).astype(np.float32)
layers = [('w_conv1_f', 150), ('w_conv3_f', 2400), ('w_fc5_f', 48000),
          ('w_fc6_f', 10080), ('w_fc7_f', 840)]
assert w.size == sum(n for _, n in layers)
out = ['// Trained bias-free LeNet-5 weights (PyTorch, 99.26% float on MNIST test set).',
       '// Written by training/export_headers.py from the train.py weights; layout matches lenet.cpp.',
       '#pragma once']
pos = 0
for name, n in layers:
    out.append('static const float %s[%d] = {' % (name, n))
    v = w[pos:pos + n]; pos += n
    for i in range(0, n, 10):
        out.append('  ' + ' '.join('%.9gf,' % x for x in v[i:i + 10]))
    out.append('};')
open('weights.h', 'w', newline='\n').write('\n'.join(out) + '\n')
print('weights.h written')

if len(sys.argv) > 2:
    d = sys.argv[2]
    img = np.fromfile(d + '/t10k-images-idx3-ubyte', np.uint8, offset=16).reshape(-1, 28, 28)[:100]
    lbl = np.fromfile(d + '/t10k-labels-idx1-ubyte', np.uint8, offset=8)[:100]
    out = ['// First 100 MNIST test images (28x28, 8-bit) and labels, for C simulation.',
           '#pragma once', '#define N_TEST 100',
           'static const unsigned char test_img[N_TEST][28][28] = {']
    for im in img:
        out.append('{' + ','.join('{' + ','.join(str(int(p)) for p in row) + '}' for row in im) + '},')
    out.append('};')
    out.append('static const unsigned char test_lbl[N_TEST] = {' + ','.join(str(int(x)) for x in lbl) + '};')
    open('mnist_test100.h', 'w', newline='\n').write('\n'.join(out) + '\n')
    print('mnist_test100.h written')
