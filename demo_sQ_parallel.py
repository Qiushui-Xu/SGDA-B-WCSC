"""
Parallel line_search for demo_sQ: one process per (N, kappa) experiment.
Each worker runs all simulations serially for its assigned experiment, which keeps
GPU concurrency bounded by the number of independent N/kappa jobs instead of
spawning one process per simulation.

Use --gpus 0,1,...,7 to place workers on multiple cards; tasks are round-robin
by task order. Tune --line_search_procs if VRAM is still tight on a device.

With multiprocessing "spawn", this module must not import torch/ALG at import
time: otherwise every worker initializes CUDA on GPU 0 before set_device runs.

Each worker sets CUDA_VISIBLE_DEVICES to a single physical id before importing
torch, so the process only sees one GPU as cuda:0. That forces matmul/kernels
onto that card (avoids high util on physical GPU 0 with idle util on other cards).
"""
import argparse
import io
import math
import multiprocessing as mp
import os
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime


def _parse_gpu_list(gpus_str, fallback_id):
    if gpus_str is None or str(gpus_str).strip() == '':
        return [int(fallback_id)]
    out = [int(x.strip()) for x in gpus_str.split(',') if x.strip() != '']
    return out if out else [int(fallback_id)]


def _parse_int_list(value):
    if isinstance(value, int):
        return [value]
    out = [int(x.strip()) for x in str(value).split(',') if x.strip() != '']
    if not out:
        raise ValueError('expected a non-empty comma-separated integer list')
    return out


def _build_parser():
    p = argparse.ArgumentParser(description='Parallel line_search over independent Q N/kappa experiments.')
    p.add_argument('--gpu', type=int, default=1, help='CUDA device for main process / single-GPU mode')
    p.add_argument(
        '--gpus',
        type=str,
        default=None,
        help='Comma-separated device indices, round-robin for each worker task, e.g. 0,1,2,3,4,5,6,7. '
             'Omit to use only --gpu for all workers (single device).',
    )
    p.add_argument('--kappa', type=str, default='5', help='Comma-separated kappa values to run, e.g. 5,50')
    p.add_argument(
        '--N',
        type=str,
        default='1,2,5',
        help='Comma-separated line-search block counts to run, e.g. 1,2,5.',
    )
    p.add_argument('--eps_ratio', type=float, default=0.1098, help='eps^2/Phi0 ratio for automatic epsilon')
    p.add_argument('--multiplier', type=float, default=1.0, help='Multiplier for initial L (up) and mu (down)')
    p.add_argument('--sim_time', type=int, default=10, help='Number of simulations per N/kappa experiment')
    p.add_argument(
        '--line_search_procs',
        type=int,
        default=None,
        help='Max concurrent worker processes. 0 = sequential. '
             'If unset: uses at most one worker per GPU and one task per (N, kappa).',
    )
    return p


def _save_record_like_line_search(opt, method, record, n_sim_for_path):
    if opt.model_type == 'Q':
        foo = opt.start_model.name
        if opt.toymodel:
            foo += '_toy'
        save_kappa = opt.kappa
    else:
        foo = opt.data_name
        save_kappa = 1
    current_time = datetime.now().strftime("%Y%m%d")
    folder_path = (f'./result_data/updated_{foo}_muy_{opt.mu_y}'
                   f'_kappa_{save_kappa}_sim_{n_sim_for_path}_{current_time}')
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    file_name = folder_path + '/' + method
    with open(file_name, "wb") as fp:
        pickle.dump(record, fp, protocol=pickle.HIGHEST_PROTOCOL)
    return folder_path


def _record_series_stats(record):
    """Summarize per-simulation series lengths (e.g. acc) for debugging small pickles."""
    out = {'n_sims': None, 'acc_len': [], 'loss_len': [], 'norm_sto_x_len': []}
    if 'acc' not in record:
        return out
    out['n_sims'] = len(record['acc'])
    loss = record.get('loss', [])
    nx_all = record.get('norm_square_sto_grad_x', [])
    for i in range(len(record['acc'])):
        a = record['acc'][i]
        out['acc_len'].append(len(a) if isinstance(a, list) else -1)
        lo = loss[i] if i < len(loss) else []
        out['loss_len'].append(len(lo) if isinstance(lo, list) else -1)
        nx = nx_all[i] if i < len(nx_all) else []
        out['norm_sto_x_len'].append(len(nx) if isinstance(nx, list) else -1)
    for name in ('acc_len', 'loss_len', 'norm_sto_x_len'):
        arr = out[name]
        if arr and all(x >= 0 for x in arr):
            out[f'{name}_min'] = min(arr)
            out[f'{name}_max'] = max(arr)
            out[f'{name}_sum'] = sum(arr)
    out['config_len'] = len(record.get('config', []))
    out['n_keys'] = len(record)
    return out


def _pickled_record_nbytes(record):
    buf = io.BytesIO()
    pickle.dump(record, buf, protocol=pickle.HIGHEST_PROTOCOL)
    return buf.tell()


def _line_search_experiment_task(task):
    """
    Import order: (1) pin one physical GPU via CUDA_VISIBLE_DEVICES, (2) import
    torch, (3) use cuda:0 in this process, (4) import ALG. This avoids implicit
    work on the default global device 0 while other GPUs only hold allocations.
    """
    import os

    (data_name, worker_gpu_id, b, kappa_config, mu_y, sim_time, max_iter, freq, stdx, stdy,
     N, gamma, mult, eps_ratio, model_type, base_seed) = task
    gamma_tag = f'{float(gamma):.2g}'.replace('.', '')
    log_path = f'q_kappa{int(kappa_config)}_n{int(N)}_sim{int(sim_time)}_gamma{gamma_tag}.log'
    w = int(worker_gpu_id)
    if w >= 0:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(w)

    import contextlib
    import traceback
    import numpy as np
    import torch

    with open(log_path, 'w', buffering=1) as log_fp:
        with contextlib.redirect_stdout(log_fp), contextlib.redirect_stderr(log_fp):
            try:
                print(
                    f'Worker start: kappa={kappa_config}, N={N}, gamma={gamma}, '
                    f'gamma_bar=0.75, physical_gpu={w}',
                    flush=True,
                )
                torch.set_default_dtype(torch.float64)
                if torch.cuda.is_available() and w >= 0:
                    torch.cuda.set_device(0)
                    device = 'cuda:0'
                else:
                    device = 'cpu'

                from ALG.Optimizer_updated import ALG
                from ALG.Utils import loaddata

                seed = int(base_seed) + int(kappa_config) * 1009 + int(N) * 9176
                torch.manual_seed(seed)
                np.random.seed(seed % (2**32 - 1))
                random.seed(seed)
                train_set = loaddata(data_name, device)
                if data_name == 'gisette':
                    train_set.data = (train_set.data - torch.min(train_set.data, dim=1, keepdim=True)[0]) / (
                        torch.max(train_set.data, dim=1, keepdim=True)[0] - torch.min(train_set.data, dim=1, keepdim=True)[0])
                opt = ALG(
                    train_set=train_set, data_name=data_name, mu_y=mu_y, kappa=kappa_config,
                    sim_time=sim_time, max_iter=max_iter,
                    freq=freq, is_show_result=False, is_save_data=False,
                    projection_y=False, projection_x=False,
                    maxsolver_step=1 / 10 / mu_y, maxsolver_tol=1e-4, maxsolver_b=10,
                    b=b, isSameInitial=True,
                    inject_noise_x=stdx, inject_noise_y=stdy,
                    device=device, model_type=model_type,
                )
                rec = opt.line_search(
                    N=N, gamma=gamma, gamma_bar=0.75, multiplier=mult, eps_ratio=eps_ratio,
                    sigma_known=False, kernal='GDA',
                )
                method = f'SGDA_B_updated_N_{N}_GDA'
                stats = _record_series_stats(rec)
                nbytes = _pickled_record_nbytes(rec)
                folder = _save_record_like_line_search(opt, method, rec, sim_time)
                print(f'Saved record to {folder}/{method}', flush=True)
                print(f'Worker done: kappa={kappa_config}, N={N}', flush=True)
                return (int(N), int(kappa_config), log_path, folder, method, stats, nbytes)
            except Exception:
                traceback.print_exc()
                raise


def main():
    import torch
    from ALG.Optimizer_updated import ALG
    from ALG.Utils import loaddata

    args = _build_parser().parse_args()
    torch.manual_seed(123)
    torch.set_default_dtype(torch.float64)

    gpu_list = _parse_gpu_list(args.gpus, args.gpu)
    try:
        main_gpu = int(gpu_list[0])
        device = f'cuda:{main_gpu}' if torch.cuda.is_available() else 'cpu'
        if torch.cuda.is_available():
            torch.cuda.get_device_name(main_gpu)
    except (AssertionError, RuntimeError, ValueError):
        device = 'cpu'

    data_name = 'gisette'
    train_set = loaddata(data_name, device)
    if data_name == 'gisette':
        train_set.data = (train_set.data - torch.min(train_set.data, dim=1, keepdim=True)[0]) / (
            torch.max(train_set.data, dim=1, keepdim=True)[0] - torch.min(train_set.data, dim=1, keepdim=True)[0])

    print(f'data:{data_name},number_of_data:{train_set.data.shape[0]},dim_features:{train_set.data.shape[1]}')

    b = 10
    n_list = _parse_int_list(args.N)
    kappa_list = _parse_int_list(args.kappa)
    sim_time = int(args.sim_time)
    n_task_parallel = len(n_list) * len(kappa_list)
    procs = args.line_search_procs
    if procs is None:
        if torch.cuda.is_available():
            procs = min(n_task_parallel, max(1, len(gpu_list)))
        else:
            procs = min(n_task_parallel, max(1, (os.cpu_count() or 1)))

    for stdx, stdy in [(1, 1)]:
        model_type = 'Q'
        mu_y = 1
        max_iter = 40000
        freq = 5000
        gamma1 = 0.8
        mult = args.multiplier
        eps_ratio = args.eps_ratio
        p_ls = 0.1
        t_ch = max(math.ceil(math.log2(3.0 / p_ls)), 1)

        def _make_optimizer(kappa_config, save_data):
            return ALG(
                train_set=train_set, data_name=data_name, mu_y=mu_y, kappa=kappa_config,
                sim_time=sim_time, max_iter=max_iter,
                freq=freq, is_show_result=True, is_save_data=save_data,
                projection_y=False, projection_x=False,
                maxsolver_step=1 / 10 / mu_y, maxsolver_tol=1e-4, maxsolver_b=10,
                b=b, isSameInitial=True,
                inject_noise_x=stdx, inject_noise_y=stdy,
                device=device, model_type=model_type,
            )

        print(
            f'Using multiplier={mult}, eps_ratio={eps_ratio}, gamma={gamma1}, gamma_bar=0.75, '
            f'N_list={n_list}, kappa_list={kappa_list}, sim_time={sim_time}'
        )

        if procs == 0:
            for kappa_config in kappa_list:
                my_optimizer = _make_optimizer(kappa_config, save_data=True)
                L = my_optimizer.start_model.L
                kappa_eff = L / mu_y
                print(f'L:{L}, mu:{mu_y}, kappa: {kappa_eff}')
                print(f'GDA: lr_y={1 / L},lr_x={1 / 16 / (kappa_eff + 1) ** 2 / L}')
                print(f'AGDA: lr_y={1 / L},lr_x={1 / 3 / L / (1 + kappa_eff) ** 2}')
                for N in n_list:
                    my_optimizer.line_search(
                        N=N, gamma=gamma1, gamma_bar=0.75, multiplier=mult,
                        eps_ratio=eps_ratio, sigma_known=False, kernal='GDA',
                    )
        else:
            sched = 'device ' + str(gpu_list[0]) if len(gpu_list) == 1 else (
                f'round-robin on GPUs {gpu_list} (~{math.ceil(n_task_parallel / len(gpu_list))} experiments per device)')
            print(
                f'Parallel line_search: {procs} max workers, {n_task_parallel} tasks '
                f'(one per N/kappa experiment, sims serial inside each task), T={t_ch}, {sched}'
            )
            base_seed = 123
            ctx = mp.get_context('spawn')
            tasks = []
            ti = 0
            for kappa_config in kappa_list:
                for N in n_list:
                    wid = int(gpu_list[ti % len(gpu_list)])
                    tasks.append((
                        data_name, wid, b, kappa_config, mu_y, sim_time, max_iter, freq, stdx, stdy,
                        N, gamma1, mult, eps_ratio, model_type, base_seed,
                    ))
                    ti += 1

            results = []
            with ProcessPoolExecutor(max_workers=procs, mp_context=ctx) as ex:
                for n_out, kappa_out, log_path, folder, method, stats, nbytes in ex.map(_line_search_experiment_task, tasks):
                    results.append((kappa_out, n_out, log_path, folder, method, stats, nbytes))

            for kappa_config, N, log_path, folder, method, stats, nbytes in sorted(results):
                print(f'Saved record for kappa={kappa_config}, N={N} to {folder}/{method}')
                print(f'  worker log: {log_path}')
                exp_cfg = sim_time * t_ch
                cfg_ok = stats.get('config_len') == exp_cfg
                print(
                    f'  record layout: n_keys={stats.get("n_keys")}, config_len={stats.get("config_len")} '
                    f'(expected {sim_time}*T: formula_T={t_ch} -> {exp_cfg} '
                    f'{"OK" if cfg_ok else "MISMATCH"}), '
                    f'acc per sim min/max/sum={stats.get("acc_len_min")}/{stats.get("acc_len_max")}/'
                    f'{stats.get("acc_len_sum")}, pickle_bytes~{nbytes}'
                )


if __name__ == '__main__':
    main()
