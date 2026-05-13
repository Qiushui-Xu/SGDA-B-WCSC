from ALG.Optimizer_updated import *
from ALG.Models import *
from ALG.Utils import *
from ALG.dataclass import *
torch.manual_seed(44)
torch.set_default_dtype(torch.float64)
import argparse
import numpy as np

parser = argparse.ArgumentParser(description='Select GPU device.')
parser.add_argument('--gpu', type=int, default=0, help='Index of the GPU to use')
# Unified defaults (same for N=1,2,5): mean(K)≈3000 over N, ell=0 M_x/M_y≈200; from unify_dro_line_search_hyperparams.py (inject 0.1/1.5).
_EPS_UNIFIED = 5.09514493129921593e-03
parser.add_argument(
    '--eps_ratio', type=float, default=None,
    help='If set, use this eps^2/Phi0 for every N. Otherwise use --eps_ratio_n1/n2/n5 (defaults all equal _EPS_UNIFIED).',
)
parser.add_argument('--eps_ratio_n1', type=float, default=_EPS_UNIFIED, help='eps^2/Phi0 when N=1')
parser.add_argument('--eps_ratio_n2', type=float, default=_EPS_UNIFIED, help='eps^2/Phi0 when N=2')
parser.add_argument('--eps_ratio_n5', type=float, default=_EPS_UNIFIED, help='eps^2/Phi0 when N=5')
parser.add_argument('--multiplier', type=float, default=1.0, help='Multiplier for initial L (up) and mu (down)')
parser.add_argument(
    '--min_k', type=int, default=1,
    help='Floor for K per contraction (default 1, effectively no minimum clipping). Use 0 to disable.',
)

# Precomputed at ell=0; same tuple for all N (unified calibration).
_DRO_CX_CY = {
    1: (3.85597865875792725e-04, 2.30693540830768497e-05),
    2: (3.85597865875792725e-04, 2.30693540830768497e-05),
    5: (3.85597865875792725e-04, 2.30693540830768497e-05),
}
args = parser.parse_args()

try:
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    torch.cuda.get_device_name(args.gpu)
except (AssertionError, RuntimeError):
    device = 'cpu'

data_name = 'gisette'
train_set = loaddata(data_name, device)
if data_name == 'gisette':
    train_set.data = (train_set.data - torch.min(train_set.data, dim=1, keepdim=True)[0]) / (
        torch.max(train_set.data, dim=1, keepdim=True)[0] - torch.min(train_set.data, dim=1, keepdim=True)[0])
    train_set.data = train_set.data[:6000]
    train_set.targets = train_set.targets[:6000]
elif data_name == 'sido0':
    train_set.data = (train_set.data - torch.min(train_set.data, dim=1, keepdim=True)[0]) / (
        torch.max(train_set.data, dim=1, keepdim=True)[0] - torch.min(train_set.data, dim=1, keepdim=True)[0])

print(f'data:{data_name},number_of_data:{train_set.data.shape[0]},dim_features:{train_set.data.shape[1]}')

for b in [200]:
    for mu_y in [0.01]:
        model_type = 'DRO'
        sim_time = 10
        freq = 500
        my_optimizer = ALG(train_set=train_set, data_name=data_name, mu_y=mu_y,
                           sim_time=sim_time, b=b,
                           freq=freq, is_show_result=True, is_save_data=True,
                           projection_y=True, projection_x=False,
                           maxsolver_step=min(10, 1 / mu_y), maxsolver_tol=1e-4, maxsolver_b=40000,
                           isSameInitial=True, optimize_batch=False,
                           inject_noise_x=0.1, inject_noise_y=1.5,
                           device=device, model_type=model_type)

        my_optimizer.start_model.estimate_var(train_set.data, train_set.targets, 200)
        L = my_optimizer.start_model.estimate_L(train_set.data, train_set.targets, data_name, load=True, b=b)
        if mu_y > L:
            L = mu_y
        kappa = L / mu_y
        lr_y = 1 / L
        lr_x = 1 / L / kappa ** 2
        print(f'L:{L}, mu:{mu_y}, kappa: {kappa}')
        print(f'GDA: lr_y={1 / L},lr_x={1 / 16 / (kappa + 1) ** 2 / L}')
        print(f'AGDA: lr_y={1 / L},lr_x={1 / 3 / L / (1 + kappa) ** 2}')

        gamma1 = 0.9

        mult = args.multiplier

        def _eps_ratio_for_n(n_block: int) -> float:
            if args.eps_ratio is not None:
                return float(args.eps_ratio)
            return {1: args.eps_ratio_n1, 2: args.eps_ratio_n2, 5: args.eps_ratio_n5}.get(
                n_block, args.eps_ratio_n1
            )

        def _cx_cy_for_n(n_block: int):
            return _DRO_CX_CY.get(n_block, _DRO_CX_CY[1])

        print(
            f'Using multiplier={mult}, eps_ratio per N: '
            f'N5={_eps_ratio_for_n(5)}, N2={_eps_ratio_for_n(2)}, N1={_eps_ratio_for_n(1)}'
            + (f' (override --eps_ratio={args.eps_ratio})' if args.eps_ratio is not None else '')
        )

        # Run adaptive_max_solver independently for each simulation
        print(f'Running adaptive_max_solver independently for {sim_time} simulations...\n')

        metrics = {
            'rel_change': [],
            'F_0_adaptive': [],
        }

        full_batch = torch.arange(my_optimizer.total_number_data).to(device)

        initial_pt_path = f'{model_type}_{my_optimizer.kappa}_initial.pt'
        StartModelSet = torch.load(initial_pt_path, map_location=device)

        for sim in range(sim_time):
            print(f'{"="*60}')
            print(f'Simulation {sim + 1}/{sim_time}')
            print(f'{"="*60}')

            my_optimizer.load_initial_model(sim)
            y_opt_adaptive = my_optimizer.adaptive_maximizer_solver(start=my_optimizer.start_model)

            history = torch.load(
                f'adaptive_max_history_{model_type}_{my_optimizer.kappa}.pt',
                map_location=device)

            last_rel_change = history['rel_change'][-1] if history['rel_change'] else float('nan')

            my_optimizer.start_model.dual_y.data = y_opt_adaptive.clone()
            F_0_adaptive = my_optimizer.start_model.loss(
                my_optimizer.data, full_batch, my_optimizer.targets).item()

            metrics['rel_change'].append(last_rel_change)
            metrics['F_0_adaptive'].append(F_0_adaptive)

            StartModelSet[sim][1] = y_opt_adaptive.clone().detach()

            print(f'  [sim={sim}] rel_change = {last_rel_change:.6e}, '
                  f'F_0_adaptive = {F_0_adaptive:.8f}\n')

        torch.save(StartModelSet, initial_pt_path)
        print(f'Saved independent y_opt for each sim to {initial_pt_path}')

        print(f'\n{"="*60}')
        print(f'Summary over {sim_time} independent simulations')
        print(f'{"="*60}')
        for key, values in metrics.items():
            arr = np.array(values)
            print(f'  {key}:')
            print(f'    values  = {arr}')
            print(f'    average = {np.mean(arr):.6e}')
            print(f'    sample_variance = {np.var(arr, ddof=1):.6e}')
            print()

        _cx5, _cy5 = _cx_cy_for_n(5)
        _cx2, _cy2 = _cx_cy_for_n(2)
        _cx1, _cy1 = _cx_cy_for_n(1)
        # result = my_optimizer.line_search(
        #     N=5, gamma=gamma1, gamma_bar=0.85, p=0.1, multiplier=mult,
        #     eps_ratio=_eps_ratio_for_n(5), cx_ratio=_cx5, cy_ratio=_cy5, min_K=args.min_k)
        result = my_optimizer.line_search(
            N=2, gamma=gamma1, gamma_bar=0.85, p=0.1, multiplier=mult,
            eps_ratio=_eps_ratio_for_n(2), cx_ratio=_cx2, cy_ratio=_cy2, min_K=args.min_k)
        # result = my_optimizer.line_search(
        #     N=1, gamma=gamma1, gamma_bar=0.85, p=0.1, multiplier=mult,
        #     eps_ratio=_eps_ratio_for_n(1), cx_ratio=_cx1, cy_ratio=_cy1, min_K=args.min_k)

        # my_optimizer.max_iter = 3000  # result['total_iter'][0]
        # sgd_b = b

        # beta = 0.9
        # lr_x_vrlm = min(kappa / 40 / L / (24 * kappa ** 2 + 8 * kappa + 5),
        #                  np.sqrt(beta) / 48 / (L + 1) / (24 * kappa ** 2 + 7 * kappa + 4)) * 100000
        # lr_y_vrlm = np.sqrt(beta) / 4 / np.sqrt(2) / L
        # result = my_optimizer.optimizer(lr_x=lr_x_vrlm, lr_y=lr_y_vrlm, b0_vrlm=6000,
        #                                 beta_vrlm=beta, method='VRLM', b=sgd_b)
        # result = my_optimizer.optimizer(lr_x=1 / 16 / (kappa + 1) ** 2 / L, lr_y=1 / L, method='GDA', b=sgd_b)
        # result = my_optimizer.optimizer(lr_x=1 / 6 / L / (1 + kappa) ** 2, lr_y=1 / L, method='AGDA', b=sgd_b)
        # result = my_optimizer.optimizer(lr_x=1 / 6 / L, lr_y=1 / 144 / L, p=2 * L,
        #                                 beta=mu_y / 144 / L / 1600, method='Smooth-AGDA', b=sgd_b)
