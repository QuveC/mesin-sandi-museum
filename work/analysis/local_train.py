"""Train one ensemble stage on the local GPU with the notebook's own code (memory-light: no EDA cell, no encoding cache)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.path.join(HERE, '..', 'nb_src', 'kebersamaan_Task3_Notebook.py')
stage = sys.argv[1] if len(sys.argv) > 1 else 'kebersamaan_m9'
os.environ.update(KB_CHILD='train', KB_TAG=stage + '_local', KB_TRAIN_ONLY=stage, KB_NGPU='1', MPLBACKEND='Agg', TASK3_DATA_DIR=DATA)
src = open(SRC, encoding='utf-8').read()
a = src.index('# ### Plot EDA ringkas'); b = src.index('# ## 3. Metrik'); src = src[:a] + src[b:]
reps = [("        if (t, r) not in self.cache_f:\n            self.cache_f[(t, r)] = encode_full(I, O)\n        return self.cache_f[(t, r)]",
         "        return encode_full(I, O)"),
        ("        if (t, r) not in self.cache_q:\n            self.cache_q[(t, r)] = encode_query(I, O[-1])\n        return self.cache_q[(t, r)]",
         "        return encode_query(I, O[-1])"),
        ("M = train_machines(train_df)\n", "M = train_machines(train_df)\ntrain_df = train_df.iloc[:0]; import gc; gc.collect()\n")]
for x, y in reps:
    assert src.count(x) == 1, x[:60]
    src = src.replace(x, y)
os.chdir(os.path.join(HERE, '..', 'nb_src'))
exec(compile(src, SRC, 'exec'), {'__name__': '__main__'})
