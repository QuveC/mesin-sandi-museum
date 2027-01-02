"""Training with automatic resume (Colab-safe).

Usage (Colab cell):   !cd $WORK_DIR && python -m src.train exp=e1 total_steps=60000
Usage (python):       from src.train import main; main({'exp': 'e1', ...})

Checkpoints: WORK_DIR/ckpt/<exp>/last.pt every `ckpt_minutes` (model, optimizer,
scaler, step, RNG states, history, best CV) and best.pt on CV improvement.
Plots (loss curve, CV vs step) and their CSV data are refreshed at every checkpoint.
"""
import os
import sys
import json
import math
import time
import random

import numpy as np
import torch

from . import common, data, tok as T, model as Mdl, decode, metric

DEFAULT_CFG = dict(
    exp='e1', split='split_v1.json', seed=42,
    d_model=512, n_layers=8, n_heads=8, dropout=0.0,
    lr=5e-4, min_lr_ratio=0.05, wd=0.1, beta2=0.95, warmup=1000, total_steps=60000,
    tokens_per_batch=24000, grad_clip=1.0,
    p_tlike=0.5, max_queries=3, wf=1.0, wq=1.0,
    eval_every=2000, eval_T_machines=300, eval_TR_machines=300, eval_beam=2,
    ckpt_minutes=15.0, max_hours=11.0, log_every=100, amp='auto', compile=False,
    data_dir=None,
)


def parse_cli(argv):
    cfg = {}
    for a in argv:
        k, v = a.split('=', 1)
        d = DEFAULT_CFG.get(k)
        if isinstance(d, bool):
            v = v.lower() in ('1', 'true', 'yes')
        elif isinstance(d, int) and '.' not in v and 'e' not in v.lower():
            v = int(v)
        elif isinstance(d, (int, float)):
            v = float(v)
        elif isinstance(d, float):
            v = float(v)
        elif d is None and v.lower() == 'none':
            v = None
        cfg[k] = v
    return cfg


def pick_amp(mode='auto'):
    if not torch.cuda.is_available():
        return None
    if mode == 'fp32':
        return None
    if mode == 'bf16' or (mode == 'auto' and torch.cuda.get_device_capability()[0] >= 8):
        return torch.bfloat16
    return torch.float16


def lr_at(step, cfg):
    if step < cfg['warmup']:
        return cfg['lr'] * (step + 1) / cfg['warmup']
    p = min(1.0, (step - cfg['warmup']) / max(1, cfg['total_steps'] - cfg['warmup']))
    return cfg['lr'] * (cfg['min_lr_ratio'] + (1 - cfg['min_lr_ratio']) * 0.5 * (1 + math.cos(math.pi * p)))


def build_model(cfg):
    return Mdl.CipherLM(d_model=cfg['d_model'], n_layers=cfg['n_layers'], n_heads=cfg['n_heads'],
                        dropout=cfg['dropout'])


def make_optimizer(model, cfg):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and 'tok.' not in n and 'typ.' not in n and 'widx.' not in n
         and 'cpos.' not in n else no_decay).append(p)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': cfg['wd']},
                              {'params': no_decay, 'weight_decay': 0.0}],
                             lr=cfg['lr'], betas=(0.9, cfg['beta2']), eps=1e-8,
                             fused=torch.cuda.is_available())


def get_batch(sampler, budget):
    eps = [sampler.sample()]
    mx = len(eps[0][0])
    while True:
        e = sampler.sample()
        m = max(mx, len(e[0]))
        if (len(eps) + 1) * m > budget:
            sampler._pending = e  # keep for next batch (no sample is wasted)
            break
        eps.append(e)
        mx = m
    return eps


class Sampler(T.EpisodeSampler):
    _pending = None

    def sample(self, tid=None):
        if self._pending is not None:
            e, self._pending = self._pending, None
            return e
        return super().sample(tid)


def save_ckpt(path, model, opt, scaler, step, sampler, hist, best, cfg, weights_only=False):
    """weights_only=True (best.pt): model weights + config + history only (~1/3 size, for inference)."""
    if weights_only:
        st = dict(model=model.state_dict(), step=step, hist=hist, best=best, cfg=cfg, model_cfg=model.cfg)
    else:
        st = dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict() if scaler else None,
                  step=step, hist=hist, best=best, cfg=cfg, model_cfg=model.cfg,
                  rng=dict(py=random.getstate(), np=np.random.get_state(), sampler=sampler.rng.get_state(),
                           torch=torch.get_rng_state(),
                           cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
    tmp = path + '.tmp'
    torch.save(st, tmp)
    os.replace(tmp, path)


def plot_progress(hist, exp, plot_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    common.set_plot_dir(plot_dir)
    tr = pd.DataFrame(hist['train'])
    if len(tr):
        common.save_plot_data(f'02_{exp}_train_loss', tr)
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        ax[0].plot(tr['step'], tr['loss'], lw=0.8, alpha=0.5, label='train loss')
        ax[0].plot(tr['step'], tr['loss'].rolling(20, min_periods=1).mean(), lw=1.5, label='smoothed')
        ev = pd.DataFrame(hist['eval'])
        if len(ev) and 'val_loss' in ev:
            ax[0].plot(ev['step'], ev['val_loss'], 'o-', label='val loss (holdout)')
        ax[0].set_yscale('log'); ax[0].set_xlabel('step'); ax[0].set_title(f'{exp}: loss'); ax[0].legend()
        ax[1].plot(tr['step'], tr['tok_acc'], lw=0.8)
        ax[1].set_xlabel('step'); ax[1].set_title('train token accuracy (targets)')
        common.save_plot(f'02_{exp}_train_loss_curve', fig, show=False)
    ev = pd.DataFrame(hist['eval'])
    if len(ev):
        common.save_plot_data(f'02_{exp}_cv_vs_step', ev)
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for c, lab in (('acc_T', 'CV-T (Acc@2)'), ('acc_TR', 'CV-TR (Acc@2)'), ('cv', 'CV combined')):
            ax.plot(ev['step'], ev[c], 'o-', label=lab)
        ax.set_xlabel('step'); ax.set_ylabel('Acc@2'); ax.set_title(f'{exp}: holdout CV (subset, beam)')
        ax.grid(alpha=0.3); ax.legend()
        common.save_plot(f'02_{exp}_cv_acc2_vs_step', fig, show=False)


@torch.no_grad()
def val_loss(model, val_sampler, n_batches, budget, device, amp_dtype):
    model.eval()
    tot, k = 0.0, 0
    for _ in range(n_batches):
        b = T.collate(get_batch(val_sampler, budget))
        tk, ty, wi, cp, lab, lw = [torch.from_numpy(x).to(device) for x in b]
        with decode.autocast_ctx(device, amp_dtype):
            loss, _ = model(tk, ty, wi, cp, lab, lw)
        tot += float(loss)
        k += 1
    model.train()
    return tot / max(k, 1)


RESUME_OVERRIDABLE = ('max_hours', 'eval_every', 'ckpt_minutes', 'log_every', 'data_dir')


def bench(cfg_over=None, n_steps=25, warm=5):
    """Measure seconds/step for a config (used to size total_steps to the session budget)."""
    cfg = dict(DEFAULT_CFG)
    cfg.update(cfg_over or {})
    P = common.get_paths(cfg['data_dir'])
    dd = common.local_data_dir(P)
    M = data.train_machines(data.load_csv(os.path.join(dd, 'train.csv')))
    split = data.load_split(os.path.join(P['SPLIT_DIR'], cfg['split']))
    sampler = Sampler(data.training_rows(M, split), seed=0)
    device, amp_dtype = 'cuda', pick_amp(cfg['amp'])
    model = build_model(cfg).to(device)
    opt = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler('cuda') if amp_dtype == torch.float16 else None
    torch.cuda.reset_peak_memory_stats()
    ntok = 0
    for i in range(n_steps + warm):
        if i == warm:
            torch.cuda.synchronize(); t0 = time.time(); ntok = 0
        b = T.collate(get_batch(sampler, cfg['tokens_per_batch']))
        tk, ty, wi, cp, lab, lw = [torch.from_numpy(x).to(device) for x in b]
        with decode.autocast_ctx(device, amp_dtype):
            loss, _ = model(tk, ty, wi, cp, lab, lw)
        opt.zero_grad()
        if scaler:
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        else:
            loss.backward(); opt.step()
        ntok += int((tk != T.PAD).sum())
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n_steps
    out = dict(sec_per_step=dt, tok_per_s=ntok / (dt * n_steps), max_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
               params_m=model.n_params() / 1e6, amp=str(amp_dtype))
    del model, opt
    torch.cuda.empty_cache()
    return out


def main(cfg_over=None):
    cfg = dict(DEFAULT_CFG)
    cfg.update(cfg_over or {})
    P = common.get_paths(cfg['data_dir'])
    exp_dir = os.path.join(P['CKPT_DIR'], cfg['exp'])
    os.makedirs(exp_dir, exist_ok=True)
    cfg_path = os.path.join(exp_dir, 'config.json')
    if os.path.exists(os.path.join(exp_dir, 'last.pt')) and os.path.exists(cfg_path):
        # resume: the saved config is authoritative (same model, same LR schedule)
        with open(cfg_path) as f:
            saved = json.load(f)
        cfg = dict(DEFAULT_CFG)
        cfg.update(saved)
        cfg.update({k: v for k, v in (cfg_over or {}).items() if k in RESUME_OVERRIDABLE})
    log = common.get_logger(f"train_{cfg['exp']}", os.path.join(P['LOG_DIR'], f"{cfg['exp']}.log"))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp_dtype = pick_amp(cfg['amp'])
    common.seed_everything(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dd = common.local_data_dir(P)
    M = data.train_machines(data.load_csv(os.path.join(dd, 'train.csv')))
    split = data.load_split(os.path.join(P['SPLIT_DIR'], cfg['split']))
    rows = data.training_rows(M, split)
    sampler = Sampler(rows, seed=cfg['seed'], p_tlike=cfg['p_tlike'], max_queries=cfg['max_queries'],
                      full_loss_weight=cfg['wf'], query_loss_weight=cfg['wq'])
    # validation: holdout machines (never trained) in the same episode format -> val loss
    hold_rows = {t: [(r, i, o) for r, (i, o) in enumerate(M[t])] for t in split['holdout'][:cfg['eval_T_machines']]}
    val_sampler = Sampler(hold_rows, seed=123, p_tlike=1.0, max_queries=3)
    eval_eps = (data.build_val_T(M, split['holdout'], seed=0, n_machines=cfg['eval_T_machines'])
                + data.build_val_TR(M, split['trsim'], n_machines=cfg['eval_TR_machines']))
    eval_q = data.flat_queries(eval_eps)

    model = build_model(cfg).to(device)
    opt = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler('cuda') if amp_dtype == torch.float16 else None
    step, best = 0, -1.0
    hist = dict(train=[], eval=[])
    last_path, best_path = os.path.join(exp_dir, 'last.pt'), os.path.join(exp_dir, 'best.pt')
    if os.path.exists(last_path):
        st = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        if scaler and st.get('scaler'):
            scaler.load_state_dict(st['scaler'])
        step, best, hist = st['step'], st['best'], st['hist']
        random.setstate(st['rng']['py'])
        np.random.set_state(st['rng']['np'])
        sampler.rng.set_state(st['rng']['sampler'])
        torch.set_rng_state(st['rng']['torch'].cpu())
        if st['rng']['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in st['rng']['cuda']])
        log.info(f'RESUMED from {last_path} at step {step} (best cv {best:.4f})')
    else:
        with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
            json.dump(cfg, f, indent=1)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    log.info(f"exp={cfg['exp']} device={gpu} amp={amp_dtype} params={model.n_params() / 1e6:.2f}M "
             f"train_machines={len(rows)} eval_queries={len(eval_q)}")
    log.info('cfg ' + json.dumps(cfg))

    fwd_model = torch.compile(model) if cfg['compile'] else model
    model.train()
    t_start = time.time()
    t_ckpt = time.time()
    run_tokens, run_loss, run_acc, run_n, t_log = 0, 0.0, 0.0, 0, time.time()

    def do_eval():
        nonlocal best
        t0 = time.time()
        vl = val_loss(model, val_sampler, 20, cfg['tokens_per_batch'], device, amp_dtype)
        preds = decode.predict_episodes(model, eval_eps, beam=cfg['eval_beam'], n_perm=1, device=device,
                                        amp_dtype=amp_dtype)
        res, _ = metric.score_predictions(eval_q, preds)
        model.train()
        rec = dict(step=step, val_loss=vl, acc_T=res['acc_T'], acc_TR=res['acc_TR'], cv=res['cv'],
                   acc1_T=res['acc1_T'], acc1_TR=res['acc1_TR'], hours=(time.time() - t_start) / 3600)
        hist['eval'].append(rec)
        log.info(f"EVAL step {step}: val_loss {vl:.4f} | CV-T {res['acc_T']:.4f} CV-TR {res['acc_TR']:.4f} "
                 f"CV {res['cv']:.4f} | acc@1 T {res['acc1_T']:.4f} | {time.time() - t0:.0f}s")
        if res['cv'] > best:
            best = res['cv']
            save_ckpt(best_path, model, opt, scaler, step, sampler, hist, best, cfg, weights_only=True)
            log.info(f'  new best -> {best_path}')

    while step < cfg['total_steps']:
        if (time.time() - t_start) / 3600 > cfg['max_hours']:
            log.info('max_hours reached, stopping gracefully')
            break
        for g in opt.param_groups:
            g['lr'] = lr_at(step, cfg)
        b = T.collate(get_batch(sampler, cfg['tokens_per_batch']))
        tk, ty, wi, cp, lab, lw = [torch.from_numpy(x).to(device, non_blocking=True) for x in b]
        with decode.autocast_ctx(device, amp_dtype):
            loss, acc = fwd_model(tk, ty, wi, cp, lab, lw)
        opt.zero_grad(set_to_none=True)
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            opt.step()
        step += 1
        run_tokens += int((tk != T.PAD).sum())
        run_loss += loss.item()
        run_acc += acc.item()
        run_n += 1
        if step % cfg['log_every'] == 0:
            dt = time.time() - t_log
            rec = dict(step=step, loss=run_loss / run_n, tok_acc=run_acc / run_n, lr=lr_at(step, cfg),
                       tok_per_s=run_tokens / dt, hours=(time.time() - t_start) / 3600)
            hist['train'].append(rec)
            log.info(f"step {step} loss {rec['loss']:.4f} acc {rec['tok_acc']:.4f} lr {rec['lr']:.2e} "
                     f"{rec['tok_per_s'] / 1e3:.1f}k tok/s bs~{tk.shape[0]}x{tk.shape[1]}")
            run_tokens, run_loss, run_acc, run_n, t_log = 0, 0.0, 0.0, 0, time.time()
        if step % cfg['eval_every'] == 0:
            do_eval()
        if (time.time() - t_ckpt) / 60 > cfg['ckpt_minutes']:
            save_ckpt(last_path, model, opt, scaler, step, sampler, hist, best, cfg)
            plot_progress(hist, cfg['exp'], P['PLOT_DIR'])
            log.info(f'checkpoint saved at step {step}')
            t_ckpt = time.time()

    if not hist['eval'] or hist['eval'][-1]['step'] != step:
        do_eval()
    save_ckpt(last_path, model, opt, scaler, step, sampler, hist, best, cfg)
    plot_progress(hist, cfg['exp'], P['PLOT_DIR'])
    hrs = (time.time() - t_start) / 3600
    log.info(f'done: step {step}, best CV {best:.4f}, session hours {hrs:.2f}')
    return dict(step=step, best=best, hist=hist)


if __name__ == '__main__':
    main(parse_cli(sys.argv[1:]))
