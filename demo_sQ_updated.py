from ALG.Optimizer_updated import *
from ALG.Models import *
from ALG.Utils import *
from ALG.dataclass import *
torch.manual_seed(123)
torch.set_default_dtype(torch.float64)
import argparse

parser = argparse.ArgumentParser(description='Select GPU device.')
parser.add_argument('--gpu', type=int, default=1, help='Index of the GPU to use')
parser.add_argument('--eps_ratio', type=float, default=0.1098, help='eps^2/Phi0 ratio for automatic epsilon')
parser.add_argument('--multiplier', type=float, default=1.0, help='Multiplier for initial L (up) and mu (down)')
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

print(f'data:{data_name},number_of_data:{train_set.data.shape[0]},dim_features:{train_set.data.shape[1]}')

b = 10
for stdx, stdy in [(1, 1)]:
    # for kappa, mu_y in [(5, 1), (10, 1), (50, 1)]:
    for kappa, mu_y in [(10, 1)]:
        model_type = 'Q'
        sim_time = 3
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

        result = my_optimizer.line_search(N=5, gamma=gamma1, multiplier=mult, eps_ratio=eps_ratio)
        result = my_optimizer.line_search(N=2, gamma=gamma1, multiplier=mult, eps_ratio=eps_ratio)
        result = my_optimizer.line_search(N=1, gamma=gamma1, multiplier=mult, eps_ratio=eps_ratio)

        if 'result' in dir() and result is not None:
            my_optimizer.max_iter = max(result['total_iter'][0], my_optimizer.max_iter)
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
        result = my_optimizer.optimizer(lr_x=1, lr_y=1, method='TiAda', b=sgd_b)
