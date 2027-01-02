# Task 3 — Mesin Sandi Museum (Datavidia ARKAV 11.0)

Upload the whole `work/` folder to `MyDrive/task-3/work/` (next to `train.csv`, `test.csv`, ...).

```
MyDrive/task-3/                      DATA_DIR
├── train.csv  test.csv  sample_submission.csv  TECHMEET ... .pdf
└── work/                            WORK_DIR
    ├── README.md  requirements.txt  experiments.md  submissions_log.md
    ├── src/                         shared code (imported by notebooks 00-03)
    │   ├── common.py                env/paths (Colab+local), seeding, save_plot, logging, experiments.md
    │   ├── data.py                  loading, task-level split, T-sim / TR-sim / test episodes
    │   ├── metric.py                Accuracy@2 (official rule), CV weighting, submission checker
    │   ├── baselines.py             lookup / identity / char-substitution baselines (+ fallback)
    │   ├── tok.py                   char tokenizer, FULL & QUERY formats, episode sampler, collate
    │   ├── model.py                 decoder-only char transformer (RoPE, SwiGLU, prefix KV-cache)
    │   ├── decode.py                beam search (mode B last word / mode A full sentence), self-consistency, top-2
    │   ├── ttt.py                   test-time training on support rows (leave-one-out episodes)
    │   └── train.py                 training loop, checkpoint every 15 min, auto-resume, plots
    ├── nb_src/                      jupytext sources of the notebooks + build.py (-> notebooks/)
    ├── notebooks/
    │   ├── 00_setup_eda.ipynb
    │   ├── 01_validation_baseline.ipynb
    │   ├── 02_train_model.ipynb
    │   ├── 03_inference_ttt.ipynb
    │   └── FINAL_submission_notebook.ipynb   (self-contained; renamed NamaTim_Task3_Notebook.ipynb)
    ├── splits/                      split_v1.json (holdout + TR-sim rows), families.csv
    ├── ckpt/<exp>/                  last.pt, best.pt, config.json
    ├── logs/                        <exp>.log (training logs)
    ├── plots/  plots/data/          every figure (PNG+PDF) + the CSV behind it
    └── submissions/                 submission_<date>_<tag>.csv
```

Rules followed: predictions come only from code/model; EDA on train only; no external or
synthetic data (augmentation = resampling/reordering original rows of one task_id); no LLM/AutoML;
no task_id hardcoding; inference loads saved weights (TTT from saved weights is automatic & seeded).
