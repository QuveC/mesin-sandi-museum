"""Load the notebook's definitions (data, split, tokenizer, model, decoding, TTT) without training/inference cells."""
import os, sys
os.environ.setdefault('MPLBACKEND', 'Agg')
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'nb_src', 'kebersamaan_Task3_Notebook.py')
_src = open(SRC, encoding='utf-8').read()
_cut = _src.index('# ## 8. Training')
_src = _src[:_cut]
# skip the EDA plot cell (slow, writes plots)
a = _src.index('# ### Plot EDA ringkas'); b = _src.index('# ## 3. Metrik')
_src = _src[:a] + _src[b:]
_cwd = os.getcwd(); os.chdir(os.path.join(HERE, '..', 'nb_src'))
G = {'__name__': 'nbdefs'}
exec(compile(_src, SRC, 'exec'), G)
os.chdir(_cwd)
