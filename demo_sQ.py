from ALG.Optimizer import *
from ALG.Models import *
from ALG.Utils import *
from ALG.dataclass import *
torch.manual_seed(123)
torch.set_default_dtype(torch.float64)
import argparse
import os
import numpy as np

parser = argparse.ArgumentParser(description='Select GPU device.')
parser.add_argument('--gpu', type=int, default=0, help='Index of the GPU to use')
parser.add_argument('--kappa', type=int, default=50, help='Kappa to use for the experiment')
parser.add_argument('--eps_ratio', type=float, default=0.1098, help='eps^2/Phi0 ratio for automatic epsilon')
parser.add_argument('--multiplier', type=float, default=1.0, help='Multiplier for initial L (up) and mu (down)')
args = parser.parse_args()

# os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
try:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.cuda.get_device_name(args.gpu)
except (AssertionError, RuntimeError):
    device = 'cpu'

data_name = 'gisette'
train_set = loaddata(data_name, device)
if data_name == 'gisette':
    train_set.data = (train_set.data - torch.min(train_set.data, dim=1, keepdim=True)[0]) / (
        torch.max(train_set.data, dim=1, keepdim=True)[0] - torch.min(train_set.data, dim=1, keepdim=True)[0])

print(f'data:{data_name},number_of_data:{train_set.data.shape[0]},dim_features:{train_set.data.shape[1]}')

b = 10
for stdx, stdy in [(1, 1)]:
    for kappa, mu_y in [(args.kappa, 1)]:
        model_type = 'Q'
        sim_time = 10
        max_iter = 40000
        freq = 5000
        my_optimizer = ALG(train_set=train_set, data_name=data_name, mu_y=mu_y, kappa=kappa,
                           sim_time=sim_time, max_iter=max_iter,
                           freq=freq, is_show_result=True, is_save_data=True,
                           projection_y=False, projection_x=False,
                           maxsolver_step=1 / 10 / mu_y, maxsolver_tol=1e-4, maxsolver_b=10,
                           b=b, isSameInitial=True,
                           inject_noise_x=stdx, inject_noise_y=stdy,
                           device=device, model_type=model_type)

        if model_type == 'Q':
            L = my_optimizer.start_model.L
        else:
            L = my_optimizer.start_model.estimate_L(train_set.data, train_set.targets, data_name, load=True)
        kappa = L / mu_y
        lr_y = 1 / L
        lr_x = 1 / L / kappa ** 2
        print(f'L:{L}, mu:{mu_y}, kappa: {kappa}')
        print(f'GDA: lr_y={1 / L},lr_x={1 / 16 / (kappa + 1) ** 2 / L}')
        print(f'AGDA: lr_y={1 / L},lr_x={1 / 3 / L / (1 + kappa) ** 2}')

        gamma1 = 0.8

        mult = args.multiplier
        eps_ratio = args.eps_ratio
        print(f'Using multiplier={mult}, eps_ratio={eps_ratio}')

        # Run adaptive_max_solver independently for each simulation
        y_exact = my_optimizer.start_model.exact_y_opt(None, None, None).clone()
        y_exact_norm = torch.norm(y_exact).item()
        print(f'\ny_exact norm: {y_exact_norm:.6f}')
        print(f'Running adaptive_max_solver independently for {sim_time} simulations...\n')

        metrics = {
            'y_y_star_norm': [],
            'y_y_star_rel': [],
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
                f'adaptive_max_history_{model_type}_{int(kappa)}.pt',
                map_location=device)

            y_diff_norm = torch.norm(y_opt_adaptive - y_exact).item()
            y_rel_norm = y_diff_norm / y_exact_norm if y_exact_norm > 0 else float('inf')

            last_rel_change = history['rel_change'][-1] if history['rel_change'] else float('nan')

            my_optimizer.start_model.dual_y.data = y_opt_adaptive.clone()
            F_0_adaptive = my_optimizer.start_model.loss(
                my_optimizer.data, full_batch, my_optimizer.targets).item()

            metrics['y_y_star_norm'].append(y_diff_norm)
            metrics['y_y_star_rel'].append(y_rel_norm)
            metrics['rel_change'].append(last_rel_change)
            metrics['F_0_adaptive'].append(F_0_adaptive)

            # Update the saved initial model with this sim's independent y_opt
            StartModelSet[sim][1] = y_opt_adaptive.clone().detach()

            print(f'  [sim={sim}] ||y-y*|| = {y_diff_norm:.6e}, '
                  f'||y-y*||/||y*|| = {y_rel_norm:.6e}, '
                  f'rel_change = {last_rel_change:.6e}, '
                  f'F_0_adaptive = {F_0_adaptive:.8f}\n')

        # Save back so each sim has its own independently computed y_opt
        torch.save(StartModelSet, initial_pt_path)
        print(f'Saved independent y_opt for each sim to {initial_pt_path}')

        print(f'\n{"="*60}')
        print(f'Summary over {sim_time} independent simulations')
        print(f'{"="*60}')
        for key, values in metrics.items():
            arr = np.array(values)
            avg = np.mean(arr)
            var = np.var(arr, ddof=1)
            print(f'  {key}:')
            print(f'    values  = {arr}')
            print(f'    average = {avg:.6e}')
            print(f'    sample_variance = {var:.6e}')
            print()

        # Now line_search will use the independently computed y_opt for each sim
        result = my_optimizer.line_search(N=5, gamma=gamma1, gamma_bar=0.75, multiplier=mult, eps_ratio=eps_ratio, sigma_known=True)
        result = my_optimizer.line_search(N=2, gamma=gamma1, gamma_bar=0.75, multiplier=mult, eps_ratio=eps_ratio, sigma_known=True)
        result = my_optimizer.line_search(N=1, gamma=gamma1, gamma_bar=0.75, multiplier=mult, eps_ratio=eps_ratio, sigma_known=True)

        sgd_b = b

        beta = 0.01
        lr_x_vrlm = min(kappa / 40 / L / (24 * kappa ** 2 + 8 * kappa + 5),
                         np.sqrt(beta) / 48 / (L + 1) / (24 * kappa ** 2 + 7 * kappa + 4)) * 1000
        lr_y_vrlm = np.sqrt(beta) / 4 / np.sqrt(2) / L
        result = my_optimizer.optimizer(lr_x=lr_x_vrlm, lr_y=lr_y_vrlm, beta_vrlm=beta, method='VRLM', b=sgd_b)
        result = my_optimizer.optimizer(lr_x=1 / 3 / L, lr_y=1 / 144 / L, p=2 * L,
                                        beta=mu_y / 144 / L / 1600, method='Smooth-AGDA', b=sgd_b)
        result = my_optimizer.optimizer(lr_x=1 / 16 / (kappa + 1) ** 2 / L, lr_y=1 / L, method='GDA', b=sgd_b)
        result = my_optimizer.optimizer(lr_x=1 / 3 / L / (1 + kappa) ** 2, lr_y=1 / L, method='AGDA', b=sgd_b)
        result = my_optimizer.optimizer(lr_x=100, lr_y=100, method='TiAda', b=sgd_b)