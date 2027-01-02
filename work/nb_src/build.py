"""Convert jupytext percent-format sources (nb_src/*.py) to .ipynb (nbformat 4) in notebooks/,
optionally executing them top-to-bottom so outputs are stored.

    python nb_src/build.py 00_setup_eda 01_validation_baseline --execute
"""
import os
import sys
import time

import jupytext
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.path.join(os.path.dirname(HERE), 'notebooks')


def build(name, execute=False, timeout=3600):
    src = os.path.join(HERE, f'{name}.py')
    code = open(src, encoding='utf-8').read()
    key = 'KB_SRC_B64 = None'
    if key in code:   # embed the notebook's own code so it can start parallel worker processes (multi-GPU)
        import base64, zlib
        blob = base64.b64encode(zlib.compress(code.encode('utf-8'), 9)).decode('ascii')
        code = code.replace(key, f"KB_SRC_B64 = '{blob}'", 1)
        with open(os.path.join(NB_DIR, f'{name}_embedded.py'), 'w', encoding='utf-8') as f:
            f.write(code)
    nb = jupytext.reads(code, fmt='py:percent')
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    nb.metadata['language_info'] = {'name': 'python'}
    nb.metadata['accelerator'] = 'GPU'
    nb.metadata['colab'] = {'provenance': [], 'gpuType': 'T4'}
    out = os.path.join(NB_DIR, f'{name}.ipynb')
    if execute:
        t0 = time.time()
        NotebookClient(nb, timeout=timeout, kernel_name='python3', resources={'metadata': {'path': NB_DIR}}).execute()
        print(f'{name}: executed in {time.time() - t0:.0f}s')
    nbformat.validate(nb)
    nbformat.write(nb, out)
    print('wrote', out)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    for n in args:
        build(n, execute='--execute' in sys.argv)
