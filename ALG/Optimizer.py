from ctypes.wintypes import MAX_PATH
import random
from typing import Optional, Sequence, final
import torch
import numpy as np
import copy
import pickle
import random
import math
import os
from datetime import datetime
from collections import OrderedDict
from importlib import reload
from ALG.Utils import projection_simplex_bisection as pj_y
from ALG.Utils import projection_simplex_sort as pjy_y2
from ALG.Utils import projection_l2 as pj_x
from ALG.Utils import getxyFromStateModel, computeGrad
from ALG.Models import ProblemDRO
from collections import defaultdict


def estimate_tilde_sigma(model: ProblemDRO, data_by_batch, target_by_batch, batch_index, b,
                         data_all=None, target_all=None,
                         pert_scale_x: Optional[float] = None,
                         pert_scale_y: Optional[float] = None):
    if model.name[0] == 'Q':
        max_std_x = 0.0
        max_std_y = 0.0
        for _ in range(100):
            grads_x = []
            grads_y = []
            rand_x = 100 + 10 * 2 * (torch.rand_like(model.x, requires_grad=True) - 0.5)
            rand_y = 100 + 10 * 2 * (torch.rand_like(model.dual_y, requires_grad=True) - 0.5)
            loss = rand_x.T @ model.A @ rand_y + 1 / 2 * rand_x.T @ model.Q @ rand_x - model.mu_y / 2 * torch.norm(rand_y) ** 2
            for _ in range(20):
                epsx = 2 * (torch.rand_like(model.x) - 0.5) * model.std_x
                epsy = 2 * (torch.rand_like(model.dual_y) - 0.5) * model.std_y
                loss2 = loss + rand_x.T @ epsx + rand_y.T @ epsy
                grad_x = torch.autograd.grad(loss2, rand_x, retain_graph=True)[0]
                grad_y = torch.autograd.grad(loss2, rand_y, create_graph=True)[0]
                grads_x.append(grad_x.clone().detach())
                grads_y.append(grad_y.clone().detach())
            grads_x = torch.stack(grads_x)
            grads_y = torch.stack(grads_y)
            std_x = torch.std(grads_x, dim=0).max().item()
            std_y = torch.std(grads_y, dim=0).max().item()
            max_std_x = max(max_std_x, std_x)
            max_std_y = max(max_std_y, std_y)
        sigma_x = max_std_x
        sigma_y = max_std_y
    else:
        if data_all is None:
            data_all = data_by_batch
        if target_all is None:
            target_all = target_by_batch
        n = int(data_all.shape[0])
        dev = data_all.device
        max_std_x = 0.0
        max_std_y = 0.0
        px = pert_scale_x if pert_scale_x is not None else float(getattr(model, 'std_x', 0) or 0.0)
        py = pert_scale_y if pert_scale_y is not None else float(getattr(model, 'std_y', 0) or 0.0)
        if px <= 0:
            px = 0.01
        if py <= 0:
            py = 0.01
        for _ in range(100):
            m = copy.deepcopy(model)
            with torch.no_grad():
                for name, p in m.named_parameters():
                    sc = py if name == 'dual_y' else px
                    noise = torch.randn_like(p.data, dtype=p.data.dtype, device=p.data.device) * sc
                    p.data.add_(noise)
                    if name == 'dual_y':
                        p.data.copy_(torch.tensor(
                            pj_y(p.data.detach().cpu().numpy()),
                            dtype=p.data.dtype, device=p.data.device))
            grads_x = []
            grads_y = []
            for _ in range(20):
                j = torch.randint(0, n, (1,), device=dev)
                d_j = torch.index_select(data_all, 0, j)
                t_j = torch.index_select(target_all, 0, j)
                m.zero_grad()
                computeGrad(m, d_j, t_j, j, 1)
                gx = torch.cat([
                    param.grad.data.flatten().clone()
                    for nm, param in m.named_parameters() if nm != 'dual_y'])
                gy = m.dual_y.grad.data.flatten().clone()
                grads_x.append(gx)
                grads_y.append(gy)
                m.zero_grad()
            gx_stack = torch.stack(grads_x)
            gy_stack = torch.stack(grads_y)
            std_x = torch.std(gx_stack, dim=0, unbiased=False).max().item()
            std_y = torch.std(gy_stack, dim=0, unbiased=False).max().item()
            max_std_x = max(max_std_x, std_x)
            max_std_y = max(max_std_y, std_y)
        sigma_x = max_std_x
        sigma_y = max_std_y
    return sigma_x, sigma_y


def estimate_sigma(model: ProblemDRO, data_by_batch, target_by_batch, batch_index, b,
                   n_samples=20, b_y=None):
    if model.name[0] == 'Q':
        grads_x = []
        grads_y = []
        b_y_use = b_y if b_y is not None else b
        for _ in range(n_samples):
            model.zero_grad()
            loss = model.loss(data_by_batch, batch_index, target_by_batch)
            epsx = torch.zeros_like(model.x)
            if model.std_x > 0 and b > 0:
                epsx = sum(2 * (torch.rand_like(model.x) - 0.5) * model.std_x
                           for _ in range(b)) / b
            epsy = torch.zeros_like(model.dual_y)
            if model.std_y > 0 and b_y_use > 0:
                epsy = sum(2 * (torch.rand_like(model.dual_y) - 0.5) * model.std_y
                           for _ in range(b_y_use)) / b_y_use
            loss2 = loss + model.x.T @ epsx + model.dual_y.T @ epsy
            loss2.backward()
            grads_x.append(torch.cat([p.grad.data.clone().flatten()
                                      for n, p in model.named_parameters() if n != 'dual_y']))
            grads_y.append(model.dual_y.grad.clone().flatten())
        grads_x = torch.stack(grads_x)
        grads_y = torch.stack(grads_y)
        var_x = torch.var(grads_x, dim=0).max()
        var_y = torch.var(grads_y, dim=0).max()
    else:
        var_x, var_y = model.estimate_var(
            data_by_batch, target_by_batch, b, sim_times=100, b_y=b_y)
    return var_x, var_y


def call_model(model_type):
    if model_type == 'Q':
        from ALG.Models import ProblemQ as Model
    elif model_type == 'DRO':
        from ALG.Models import ProblemDRO as Model
    elif model_type == 'Test':
        from ALG.Models import ProblemTest as Model
    elif model_type == 'FairCNN':
        from ALG.Models import FairCNN as Model
    return Model


# Pickle layout under ./result_data/:
# Line-search saves: updated_{data}_muy_{mu_y}_kappa_{kappa}_sim_{sim}_{date}/
# Baseline saves:    {data}_muy_{mu_y}_kappa_{kappa}_b_{b}/


def estimate_L_mu(Q_model):
    mu_list = []
    L_list = []
    for _ in range(100):
        x1 = torch.randn(Q_model.d_x, 1, device=Q_model.device, requires_grad=True)
        x2 = torch.randn(Q_model.d_x, 1, device=Q_model.device, requires_grad=True)
        y1 = torch.randn(Q_model.d_y, 1, device=Q_model.device, requires_grad=True)
        y2 = torch.randn(Q_model.d_y, 1, device=Q_model.device, requires_grad=True)

        loss11 = x1.T @ Q_model.A @ y1 + 1 / 2 * x1.T @ Q_model.Q @ x1 - Q_model.mu_y / 2 * torch.norm(y1) ** 2
        loss12 = x1.T @ Q_model.A @ y2 + 1 / 2 * x1.T @ Q_model.Q @ x1 - Q_model.mu_y / 2 * torch.norm(y2) ** 2
        grad_y1 = torch.autograd.grad(loss11, y1, create_graph=True)[0]
        grad_y2 = torch.autograd.grad(loss12, y2, create_graph=True)[0]
        numerator = -(grad_y1 - grad_y2).T @ (y1 - y2)
        denominator = torch.norm(y1 - y2) ** 2
        mu_list.append(numerator / denominator)

        loss1 = x1.T @ Q_model.A @ y1 + 1 / 2 * x1.T @ Q_model.Q @ x1 - Q_model.mu_y / 2 * torch.norm(y1) ** 2
        loss2 = x2.T @ Q_model.A @ y2 + 1 / 2 * x2.T @ Q_model.Q @ x2 - Q_model.mu_y / 2 * torch.norm(y2) ** 2
        grad_x1, grad_y1 = torch.autograd.grad(loss1, (x1, y1), create_graph=True)
        grad_x2, grad_y2 = torch.autograd.grad(loss2, (x2, y2), create_graph=True)
        numerator = torch.abs((grad_x1 - grad_x2).T @ (x1 - x2) + (grad_y1 - grad_y2).T @ (y1 - y2))
        z1 = torch.cat([x1, y1])
        z2 = torch.cat([x2, y2])
        denominator = torch.norm(z1 - z2) ** 2
        L_list.append(numerator / denominator)

    estimated_mu = torch.tensor(mu_list).min()
    estimated_L = torch.tensor(L_list).max()
    return estimated_L, estimated_mu


class ALG():
    def __init__(self, train_set, data_name, mu_y, kappa=10,
                 sim_time=3, max_epoch=100, max_iter=100, b=6000,
                 maxsolver_step=0.01, maxsolver_tol=1e-4, maxsolver_b=6000,
                 is_show_result=False, is_save_data=False, freq=500,
                 device='cuda',
                 projection_y=False, projection_x=False,
                 model_type='DRO', toymodel=False,
                 inject_noise_x=0, inject_noise_y=0,
                 isSameInitial=False, optimize_batch=False):

        self.sim_time = sim_time
        self.max_epoch = max_epoch
        self.max_iter = max_iter
        self.b = b
        self.is_show_result = is_show_result
        self.freq = freq
        self.is_save_data = is_save_data
        self.device = device
        self.maxsolver_step = maxsolver_step
        self.maxsolver_tol = maxsolver_tol
        self.maxsolver_b = maxsolver_b

        self.mu_y = mu_y
        self.kappa = kappa
        self.Dy = 1e6
        self.projection_y = projection_y
        self.projection_x = projection_x
        self.std_x = inject_noise_x
        self.std_y = inject_noise_y
        self.y_sum_eps = 0

        if model_type == 'Q':
            self.min_iter = 100000
        else:
            self.min_iter = 3000

        self.model_type = model_type
        self.data_name = data_name
        self.data = train_set.data.clone()
        self.targets = train_set.targets.clone()
        self.total_number_data = len(train_set.targets)

        self.isSameInitial = isSameInitial
        self.toymodel = toymodel
        self.optimize_batch = optimize_batch

        self.reset_all()

        if model_type == 'FairCNN':
            self.data_size = ((train_set.data.shape[1], train_set.data.shape[2]), len(train_set.targets))
            self.data_number_in_each_epoch = train_set.data.shape[0]
        elif model_type == 'Q':
            if toymodel:
                self.data_size = (1, 1)
            else:
                self.data_size = (30, 30)
            self.data_number_in_each_epoch = 1
        else:
            self.data_size = (len(train_set.data[0]), len(train_set.targets))
            self.data_number_in_each_epoch = self.total_number_data

        try:
            self.load_initial_model(0)
        except:
            self.generate_initial_model()
            self.load_initial_model(0)

        if model_type == 'Q':
            estimated_L, estimated_mu = estimate_L_mu(self.start_model)
            geo_mean = torch.sqrt(estimated_L * estimated_mu)
            self.estimated_L = geo_mean
            self.estimated_mu = geo_mean
        else:
            self.estimated_L = self.mu_y
            self.estimated_mu = self.mu_y


    def generate_initial_model(self, use_adaptive=True):
        StartModelSet = {}
        full_batch = torch.arange(self.total_number_data).to(self.device)
        for i in range(self.sim_time):
            model_type = self.model_type
            mu_y = self.mu_y
            device = self.device
            kappa = self.kappa
            Model = call_model(model_type)
            start_model = Model(self.data_size, mu_y, kappa, device=device,
                                injected_noise_x=self.std_x, injected_noise_y=self.std_y).to(device)

            original_y = start_model.dual_y.data.clone()

            y_opt_fixed = self.maximizer_solver(start=start_model, lr_y=self.maxsolver_step)
            y_opt_adaptive = self.adaptive_maximizer_solver(start=start_model)

            start_model.dual_y.data = y_opt_fixed.clone()
            F_0_fixed = start_model.loss(self.data, full_batch, self.targets).item()

            start_model.dual_y.data = y_opt_adaptive.clone()
            F_0_adaptive = start_model.loss(self.data, full_batch, self.targets).item()

            start_model.dual_y.data = original_y

            delta_y = torch.norm(y_opt_adaptive - y_opt_fixed).item() ** 2

            print(f'[generate_initial_model sim={i}] '
                  f'||y*_adaptive - y*_fixed||^2 = {delta_y:.6e}, '
                  f'F_0_fixed = {F_0_fixed:.6f}, F_0_adaptive = {F_0_adaptive:.6f}, '
                  f'|diff| = {abs(F_0_adaptive - F_0_fixed):.6e}')

            y_opt = y_opt_adaptive if use_adaptive else y_opt_fixed

            model_copy = Model(self.data_size, mu_y, kappa, device=device,
                               injected_noise_x=self.std_x, injected_noise_y=self.std_y).to(device)
            model_bk = Model(self.data_size, mu_y, kappa, device=device,
                             injected_noise_x=self.std_x, injected_noise_y=self.std_y).to(device)
            if self.isSameInitial:
                for i in range(self.sim_time):
                    StartModelSet[i] = [copy.deepcopy(start_model), y_opt.clone().detach(),
                                        copy.deepcopy(model_copy), copy.deepcopy(model_bk)]
                break
            StartModelSet[i] = [start_model, y_opt, model_copy, model_bk]
        torch.save(StartModelSet, f'{self.model_type}_{self.kappa}_initial.pt')

    def load_initial_model(self, sim_time):
        start = torch.load(f'{self.model_type}_{self.kappa}_initial.pt', map_location=self.device)
        self.start_model, self.y_opt, self.model_copy, self.model_bk = start[sim_time]


    def reset_all(self, T=1):
        self.sim_time = self.sim_time * T
        self.record = {}
        for key in ['loss', 'primalF', 'acc',
                     'norm_square_sto_grad_x', 'norm_square_sto_grad_y',
                     'norm_square_full_grad_x', 'norm_square_full_grad_y',
                     'lr_x', 'lr_y', 'l(small)', 'L(large)', 'Deltak']:
            self.record[key] = [[] for _ in range(self.sim_time)]

        for key in ['total_sample_complexity', 'total_oracle_complexity',
                     'total_iter', 'total_epoch',
                     'sample_complexity', 'oracle_complexity', 'iter', 'epoch']:
            self.record[key] = [0 for _ in range(self.sim_time)]

        for key in ['total_sample_complexity_counter', 'total_oracle_complexity_counter',
                     'total_iter_counter', 'total_epoch_counter',
                     'sample_complexity_counter', 'oracle_complexity_counter',
                     'iter_counter', 'epoch_counter']:
            self.record[key] = [[] for _ in range(self.sim_time)]

        self.record['contraction_times'] = [-1 for _ in range(self.sim_time)]
        self.record['config'] = [{} for _ in range(self.sim_time)]
        self.zt_Smooth_AGDA = {}
        self.sim_time = self.sim_time // T

    def reset_contraction(self, s):
        for key in ['sample_complexity', 'oracle_complexity', 'iter', 'epoch']:
            self.record[key][s] = 0
        for key in ['sample_complexity_counter', 'oracle_complexity_counter',
                     'iter_counter', 'epoch_counter',
                     'total_sample_complexity_counter', 'total_oracle_complexity_counter',
                     'total_iter_counter', 'total_epoch_counter',
                     'loss', 'primalF', 'acc',
                     'norm_square_sto_grad_x', 'norm_square_sto_grad_y',
                     'norm_square_full_grad_x', 'norm_square_full_grad_y']:
            self.record[key][s] = []
        self.record['config'][s] = {}

    def pickbestParal(self, T):
        record_copy = {}
        for key in self.record:
            record_copy[key] = [None for _ in range(self.sim_time)]
        idx = -1
        for s in range(self.sim_time):
            min_idx = s
            min_grad_norm = np.inf
            total_sample_complexity = 0
            total_oracle_complexity = 0
            for _ in range(T):
                idx += 1
                if not self.record['norm_square_sto_grad_x'][idx]:
                    continue
                cur_grad_norm = min([
                    self.record['norm_square_sto_grad_x'][idx][i] +
                    self.record['norm_square_sto_grad_y'][idx][i]
                    for i in range(len(self.record['norm_square_sto_grad_x'][idx]))
                ])
                total_sample_complexity += self.record['total_sample_complexity'][idx]
                total_oracle_complexity += self.record['total_oracle_complexity'][idx]
                if cur_grad_norm < min_grad_norm:
                    min_idx = idx
                    min_grad_norm = cur_grad_norm
            for key in self.record:
                if key == 'config':
                    record_copy[key] = self.record[key]
                else:
                    record_copy[key][s] = copy.deepcopy(self.record[key][min_idx])
            record_copy['total_sample_complexity'][s] = total_sample_complexity
            record_copy['total_oracle_complexity'][s] = total_oracle_complexity
        return record_copy


    def prepare_batch(self, model, b):
        """Prepare a batch of data for sigma estimation functions."""
        if self.model_type == 'Q':
            return None, None, None
        data_loader_dumb = self.batchselect()
        batch_index = data_loader_dumb[:min(b, len(data_loader_dumb))]
        data_by_batch = torch.index_select(self.data, 0, index=batch_index)
        target_by_batch = torch.index_select(self.targets, 0, index=batch_index)
        return data_by_batch, target_by_batch, batch_index

    def sample_batch(self, size):
        """Sample a random batch of indices of the given size."""
        if self.model_type == 'Q':
            return torch.tensor([], device=self.device, dtype=torch.long)
        size = max(1, min(size, self.total_number_data))
        return torch.randperm(self.total_number_data, device=self.device)[:size]

    def compute_separate_grads(self, model, M_x, M_y):
        if self.model_type == 'Q':
            model.zero_grad()
            loss = model.loss(None, None, None)
            epsx = torch.zeros_like(model.x)
            epsy = torch.zeros_like(model.dual_y)
            if model.std_x > 0 and M_x > 0:
                epsx = sum(2 * (torch.rand_like(model.x) - 0.5) * model.std_x
                           for _ in range(M_x)) / M_x
            if model.std_y > 0 and M_y > 0:
                epsy = sum(2 * (torch.rand_like(model.dual_y) - 0.5) * model.std_y
                           for _ in range(M_y)) / M_y
            loss2 = loss + model.x.T @ epsx + model.dual_y.T @ epsy
            loss2.backward()
        else:
            batch_x = self.sample_batch(M_x)
            data_x = torch.index_select(self.data, 0, index=batch_x)
            target_x = torch.index_select(self.targets, 0, index=batch_x)
            model.zero_grad()
            computeGrad(model, data_x, target_x, batch_x, M_x)
            saved_x_grads = {}
            for name, param in model.named_parameters():
                if name != 'dual_y':
                    saved_x_grads[name] = param.grad.data.clone()

            batch_y = self.sample_batch(M_y)
            data_y = torch.index_select(self.data, 0, index=batch_y)
            target_y = torch.index_select(self.targets, 0, index=batch_y)
            model.zero_grad()
            computeGrad(model, data_y, target_y, batch_y, M_y)

            for name, param in model.named_parameters():
                if name != 'dual_y':
                    param.grad.data = saved_x_grads[name]

    def compute_grad_mapping_norm(self, model, eta_x, eta_y):
        flattened_x = torch.cat([param.data.clone().flatten()
                                 for name, param in model.named_parameters()
                                 if name != 'dual_y'])
        flattened_grad = torch.cat([param.grad.data.clone().flatten()
                                    for name, param in model.named_parameters()
                                    if name != 'dual_y'])
        if self.projection_x:
            proj_center = flattened_x - eta_x * flattened_grad
            proj_result = torch.tensor(
                pj_x(proj_center.cpu().detach().numpy()),
                dtype=torch.float64, device=self.device)
            grad_x_sq = torch.norm(1.0 / eta_x * (proj_result - flattened_x)).item() ** 2
        else:
            grad_x_sq = torch.norm(flattened_grad).item() ** 2

        grad_y_sq = 0.0
        for name, param in model.named_parameters():
            if name == 'dual_y':
                if self.projection_y:
                    proj_center = param.data.clone() + eta_y * param.grad.data.clone()
                    y_new = torch.tensor(
                        pj_y(proj_center.cpu().detach().numpy()),
                        dtype=torch.float64, device=self.device)
                    gm_y = 1.0 / eta_y * (y_new - param.data.clone())
                    grad_y_sq = torch.norm(gm_y).item() ** 2
                else:
                    grad_y_sq = torch.norm(param.grad.data).item() ** 2
        return grad_x_sq, grad_y_sq

    def estimate_gradient_variance(self, model, batch_size, var_type='x', n_estimates=20):
        grads = []
        for _ in range(n_estimates):
            if self.model_type == 'Q':
                model.zero_grad()
                loss = model.loss(None, None, None)
                if var_type == 'x' and model.std_x > 0:
                    eps = 2 * (torch.rand_like(model.x) - 0.5) * model.std_x
                    loss2 = loss + model.x.T @ eps
                elif var_type == 'y' and model.std_y > 0:
                    eps = 2 * (torch.rand_like(model.dual_y) - 0.5) * model.std_y
                    loss2 = loss + model.dual_y.T @ eps
                else:
                    return 0.0
                loss2.backward()
            else:
                batch = self.sample_batch(batch_size)
                data_batch = torch.index_select(self.data, 0, index=batch)
                target_batch = torch.index_select(self.targets, 0, index=batch)
                model.zero_grad()
                computeGrad(model, data_batch, target_batch, batch, batch_size)

            if var_type == 'x':
                grad = torch.cat([param.grad.data.clone().flatten()
                                  for name, param in model.named_parameters()
                                  if name != 'dual_y'])
            else:
                for name, param in model.named_parameters():
                    if name == 'dual_y':
                        grad = param.grad.data.clone().flatten()
            grads.append(grad)

        grads = torch.stack(grads)
        mean_grad = grads.mean(dim=0)
        diffs = grads - mean_grad.unsqueeze(0)
        per_estimate_sq = torch.sum(diffs ** 2, dim=1)
        sample_var = per_estimate_sq.sum().item() / max(n_estimates - 1, 1)

        if self.model_type == 'Q':
            return sample_var
        else:
            return batch_size * sample_var

    def compute_sample_variance(self, model, n_grads=100):
        grads_x = []
        grads_y = []
        for _ in range(n_grads):
            if self.model_type == 'Q':
                model.zero_grad()
                loss = model.loss(None, None, None)
                epsx = 2 * (torch.rand_like(model.x) - 0.5) * model.std_x
                epsy = 2 * (torch.rand_like(model.dual_y) - 0.5) * model.std_y
                loss2 = loss + model.x.T @ epsx + model.dual_y.T @ epsy
                loss2.backward()
            else:
                idx = torch.randint(0, self.total_number_data, (1,), device=self.device)
                data_batch = torch.index_select(self.data, 0, index=idx)
                target_batch = torch.index_select(self.targets, 0, index=idx)
                model.zero_grad()
                computeGrad(model, data_batch, target_batch, idx, 1)

            gx = torch.cat([p.grad.data.clone().flatten()
                            for n, p in model.named_parameters() if n != 'dual_y'])
            gy = None
            for n, p in model.named_parameters():
                if n == 'dual_y':
                    gy = p.grad.data.clone().flatten()
            grads_x.append(gx)
            grads_y.append(gy)

        grads_x = torch.stack(grads_x)
        grads_y = torch.stack(grads_y)
        mean_x = grads_x.mean(dim=0)
        mean_y = grads_y.mean(dim=0)
        var_x = torch.sum((grads_x - mean_x) ** 2).item() / max(n_grads - 1, 1)
        var_y = torch.sum((grads_y - mean_y) ** 2).item() / max(n_grads - 1, 1)
        return var_x, var_y

    def estimate_initial_sigma(self, n_points=100, n_grads=20):
        Model = call_model(self.model_type)
        max_var_x = 0.0
        max_var_y = 0.0

        for i in range(n_points):
            model_tmp = Model(
                data_size=self.data_size, mu_y=self.mu_y, kappa=self.kappa,
                device=self.device, injected_noise_x=self.std_x,
                injected_noise_y=self.std_y).to(self.device)

            var_x, var_y = self.compute_sample_variance(model_tmp, n_grads)
            max_var_x = max(max_var_x, var_x)
            max_var_y = max(max_var_y, var_y)

        sigma_x_0 = math.sqrt(max(max_var_x, 1e-16))
        sigma_y_0 = math.sqrt(max(max_var_y, 1e-16))
        print(f'[estimate_initial_sigma] sigma_x_0={sigma_x_0:.6f}, sigma_y_0={sigma_y_0:.6f} '
              f'(var_x={max_var_x:.6f}, var_y={max_var_y:.6f})')
        return sigma_x_0, sigma_y_0


    def sgda_b_step(self, model, eta_x, eta_y, chosen_block):
        """Simultaneous SGDA-B: update x-block and y using pre-computed grads."""
        flattened_x = torch.cat([param.data.clone().flatten()
                                 for name, param in model.named_parameters()
                                 if name != 'dual_y'])
        flattened_grad = torch.cat([param.grad.data.clone().flatten()
                                    for name, param in model.named_parameters()
                                    if name != 'dual_y'])

        if self.projection_x:
            proj_center = flattened_x[chosen_block] - eta_x * flattened_grad[chosen_block]
            flattened_x[chosen_block] = torch.tensor(
                pj_x(proj_center.cpu().detach().numpy()),
                dtype=torch.float64, device=self.device)
        else:
            flattened_x[chosen_block] = flattened_x[chosen_block] - eta_x * flattened_grad[chosen_block]

        idx = 0
        for name, param in model.named_parameters():
            if name != 'dual_y':
                num_params = param.numel()
                param.data = flattened_x[idx:idx + num_params].view(param.shape)
                idx += num_params
            elif name == 'dual_y':
                if self.projection_y:
                    proj_center = param.data + eta_y * param.grad.data
                    param.data = torch.tensor(
                        pj_y(proj_center.cpu().detach().numpy()),
                        dtype=torch.float64, device=self.device)
                else:
                    param.data = param.data + eta_y * param.grad.data

    def agda_b_step(self, model, eta_x, eta_y, chosen_block, M_y):
        """Alternating AGDA-B: update x-block first, recompute grad, then update y."""
        flattened_x = torch.cat([param.data.clone().flatten()
                                 for name, param in model.named_parameters()
                                 if name != 'dual_y'])
        flattened_grad = torch.cat([param.grad.data.clone().flatten()
                                    for name, param in model.named_parameters()
                                    if name != 'dual_y'])

        if self.projection_x:
            proj_center = flattened_x[chosen_block].clone() - eta_x * flattened_grad[chosen_block].clone()
            flattened_x[chosen_block] = torch.tensor(
                pj_x(proj_center.cpu().detach().numpy()),
                dtype=torch.float64, device=self.device)
        else:
            flattened_x[chosen_block] = (flattened_x[chosen_block].clone()
                                         - eta_x * flattened_grad[chosen_block].clone())

        idx = 0
        for name, param in model.named_parameters():
            if name != 'dual_y':
                num_params = param.numel()
                param.data = flattened_x[idx:idx + num_params].clone().view(param.shape)
                idx += num_params

        if self.model_type == 'Q':
            model.zero_grad()
            loss = model.loss(None, None, None)
            epsy = torch.zeros_like(model.dual_y)
            if model.std_y > 0 and M_y > 0:
                epsy = sum(2 * (torch.rand_like(model.dual_y) - 0.5) * model.std_y
                           for _ in range(M_y)) / M_y
            loss2 = loss + model.dual_y.T @ epsy
            loss2.backward()
        else:
            batch_y = self.sample_batch(M_y)
            data_y = torch.index_select(self.data, 0, index=batch_y)
            target_y = torch.index_select(self.targets, 0, index=batch_y)
            model.zero_grad()
            computeGrad(model, data_y, target_y, batch_y, M_y)

        for name, param in model.named_parameters():
            if name == 'dual_y':
                if self.projection_y:
                    proj_center = param.data + eta_y * param.grad.data
                    param.data = torch.tensor(
                        pj_y(proj_center.cpu().detach().numpy()),
                        dtype=torch.float64).to(self.device)
                else:
                    param.data = param.data + eta_y * param.grad.data
        model.zero_grad()

    # ------------------------------------------------------------------ #
    # Main line_search implementing the updated pseudocode          #
    # ------------------------------------------------------------------ #

    def line_search(self, gamma=0.8, N=1,
                    sigma_x_0=None, sigma_y_0=None,
                    mu_0=None, L_0=None, multiplier=1.0,
                    p=0.1, gamma_bar=0.85,
                    eps_ratio=0.1098,
                    cx_ratio: Optional[float] = None,
                    cy_ratio: Optional[float] = None,
                    mu_known=True, sigma_known=False,
                    method=None, kernal='GDA', max_contraction=100,
                    sim_indices: Optional[Sequence[int]] = None,
                    min_K: Optional[int] = 1):
        saved_full_sim_time = self.sim_time
        if sim_indices is not None:
            if len(sim_indices) == 0:
                raise ValueError("sim_indices must be non-empty when provided")
            self._sim_index_map = [int(x) for x in sim_indices]
            self.sim_time = len(self._sim_index_map)
        else:
            self._sim_index_map = None
        T = max(math.ceil(math.log2(3.0 / p)), 1)
        self._line_search_full_sim_count = saved_full_sim_time
        try:
            self.reset_all(T=T)
            return self._line_search_run(gamma, N, sigma_x_0, sigma_y_0, mu_0, L_0, multiplier, p, gamma_bar,
                                        eps_ratio, cx_ratio, cy_ratio,
                                        mu_known, sigma_known, method, kernal, max_contraction, T,
                                        min_K=min_K)
        finally:
            self.sim_time = saved_full_sim_time
            for attr in ('_sim_index_map', '_line_search_full_sim_count'):
                if hasattr(self, attr):
                    delattr(self, attr)

    def _line_search_run(self, gamma, N, sigma_x_0, sigma_y_0, mu_0, L_0, multiplier, p, gamma_bar,
                        eps_ratio, cx_ratio, cy_ratio,
                        mu_known, sigma_known, method, kernal, max_contraction, T,
                        min_K: Optional[int] = 3000):

        if not method:
            method = f'SGDA_B_updated_N_{N}_{kernal}'
        Model = call_model(self.model_type)
        rho = (math.sqrt(1 + 12.0 / N) - 1) / 24.0

        flattened_x_dim = torch.cat([
            param.flatten() for name, param in self.start_model.named_parameters()
            if name != 'dual_y'
        ])
        n_x = flattened_x_dim.shape[0]
        n_y = 0
        for name, param in self.start_model.named_parameters():
            if name == 'dual_y':
                n_y = param.numel()

        C_2 = math.log(1.0 + 4.0 / p)

        cached_est_sx_sim0 = None
        cached_est_sy_sim0 = None
        if (not sigma_known) and (sigma_x_0 is None or sigma_y_0 is None):
            self.load_initial_model(0)
            self.start_model.dual_y.data = self.y_opt.clone()
            b0 = min(self.b, len(self.targets))
            db0, tb0, bi0 = self.prepare_batch(self.start_model, b0)
            sx0, sy0 = estimate_tilde_sigma(
                self.start_model, db0, tb0, bi0, b0,
                data_all=self.data, target_all=self.targets,
                pert_scale_x=float(self.std_x) if self.std_x > 0 else None,
                pert_scale_y=float(self.std_y) if self.std_y > 0 else None,
            )
            cached_est_sx_sim0 = float(sx0)
            cached_est_sy_sim0 = float(sy0)

        for sim in range(self.sim_time):
            init_sim = self._sim_index_map[sim] if getattr(self, '_sim_index_map', None) is not None else sim
            self.load_initial_model(init_sim)
            self.start_model.dual_y.data = self.y_opt.clone()

            if mu_known:
                tilde_L = float(L_0 if L_0 is not None else self.mu_y) / gamma
                tilde_mu = float(mu_0 if mu_0 is not None else self.mu_y)
            else:
                tilde_L = float(L_0 if L_0 is not None else self.estimated_L) / multiplier
                tilde_mu = float(mu_0 if mu_0 is not None else self.estimated_mu) * multiplier

            b_for_est = min(self.b, len(self.targets))
            data_by_batch, target_by_batch, batch_index = self.prepare_batch(self.start_model, b_for_est)
            if sigma_known:
                sigma_x_0_val = 1.0
                sigma_y_0_val = 1.0
            elif sigma_x_0 is None or sigma_y_0 is None:
                if sigma_x_0 is None:
                    sigma_x_0_val = cached_est_sx_sim0
                else:
                    sigma_x_0_val = float(sigma_x_0)
                if sigma_y_0 is None:
                    sigma_y_0_val = cached_est_sy_sim0
                else:
                    sigma_y_0_val = float(sigma_y_0)
            else:
                sigma_x_0_val = float(sigma_x_0)
                sigma_y_0_val = float(sigma_y_0)

            tilde_sigma_x = sigma_x_0_val
            tilde_sigma_y = sigma_y_0_val
            sigma_x = tilde_sigma_x
            sigma_y = tilde_sigma_y

            sigma_0_sq = sigma_x_0_val ** 2 + sigma_y_0_val ** 2
            C_1_x = sigma_0_sq / sigma_x_0_val ** 2 if sigma_x_0_val > 0 else 1.0
            C_1_y = sigma_0_sq / sigma_y_0_val ** 2 if sigma_y_0_val > 0 else 1.0

            print(f'[sim={init_sim}] Initial tilde_sigma_x={tilde_sigma_x:.6f}, '
                  f'tilde_sigma_y={tilde_sigma_y:.6f}, sigma_0_sq={sigma_0_sq:.6f}',
                  flush=True)

            full_batch = torch.arange(self.total_number_data).to(self.device)
            self.model_copy.load_state_dict(copy.deepcopy(self.start_model.state_dict()))
            F_0_val = self.model_copy.loss(self.data, full_batch, self.targets).item()
            F_bar_val = self.start_model.F_lower
            delta_val = torch.norm(self.start_model.dual_y - self.y_opt).item() ** 2

            Phi_0 = max(F_0_val - F_bar_val, 1e-16)
            eps = math.sqrt(eps_ratio * Phi_0)
            print(f'[sim={init_sim}] Phi0={F_0_val:.4f}, F_bar={F_bar_val}, '
                  f'eps={eps:.6f} (eps^2/Phi0={eps**2/Phi_0:.4f})',
                  flush=True)

            if self.model_type == 'DRO':
                if cx_ratio is None or cy_ratio is None:
                    raise ValueError(
                        'DRO line_search requires cx_ratio and cy_ratio (precomputed at ell=0; '
                        'see demo_sDRO / demo_sDRO_parallel).'
                    )
                Cx_ratio = float(cx_ratio)
                Cy_ratio = float(cy_ratio)
                C_x = Cx_ratio * Phi_0
                C_y = Cy_ratio * Phi_0
            else:
                Cx_ratio = 1.802e-3
                Cy_ratio = 7.391e-5
                C_x = Cx_ratio * Phi_0
                C_y = Cy_ratio * Phi_0

            print(f'[sim={init_sim}] C_x={C_x:.6e}, C_y={C_y:.6e}, '
                  f'Cx_ratio={Cx_ratio:.3e}, Cy_ratio={Cy_ratio:.3e}, Phi_0={Phi_0:.4f}',
                  flush=True)

            found = False

            for ell in range(max_contraction):
                eta_y = 1.0 / tilde_L
                mu_eff = self.mu_y if mu_known else tilde_mu
                eta_x = N * rho * mu_eff ** 2 * eta_y ** 3

                # K derived from fixed eps
                K_raw = 64.0 * tilde_L ** 3 / (eps ** 2 * mu_eff) * (
                    max(0, F_0_val - F_bar_val) / (rho * mu_eff) + 6.0 * delta_val
                )
                K = max(int(math.ceil(K_raw)), 1)
                if min_K is not None and int(min_K) > 0:
                    K = max(K, int(min_K))

                mu_eta = mu_eff * eta_y
                Psi = 1.0 + 6.0 / mu_eta * (2.0 - mu_eta) / (1.0 - mu_eta) if mu_eta < 1.0 else float('inf')

                M_x = max(int(math.ceil(
                    C_x * 72.0 / eps ** 2 * (
                        C_1_x * math.log(n_x + 1) * tilde_sigma_x ** 2
                        + C_2 * sigma_0_sq / gamma_bar ** (2 * ell)
                    )
                )), 2)
                M_y = max(int(math.ceil(
                    C_y * 72.0 / eps ** 2 * (
                        C_1_y * math.log(n_y + 1) * tilde_sigma_y ** 2
                        + C_2 * sigma_0_sq / gamma_bar ** (2 * ell) * Psi
                    )
                )), 2)

                if self.model_type != 'Q':
                    M_x = min(M_x, self.total_number_data)
                    M_y = min(M_y, self.total_number_data)

                lr_x = eta_x
                lr_y = eta_y
                b_eff = max(M_x, M_y)

                print(f'[sim={init_sim}, contraction={ell}] '
                      f'L={tilde_L:.4f}, mu_eff={mu_eff:.6f}, eps={eps:.4f}, '
                      f'sigma_x={sigma_x:.4f}, sigma_y={sigma_y:.4f}, '
                      f'tilde_sigma_x={tilde_sigma_x:.4f}, tilde_sigma_y={tilde_sigma_y:.4f}, '
                      f'K={K}, M_x={M_x}, M_y={M_y}, T={T}, Psi={Psi:.2f}, '
                      f'eta_x={eta_x:.2e}, eta_y={eta_y:.2e}',
                      flush=True)

                k_tildes = [random.randint(0, K - 1) for _ in range(T)]
                run_results = []

                for t in range(T):
                    s = sim * T + t
                    self.reset_contraction(s)
                    self.record['contraction_times'][s] = ell

                    self.model_curr = Model(
                        data_size=self.data_size, mu_y=self.mu_y, kappa=self.kappa,
                        device=self.device, injected_noise_x=self.std_x,
                        injected_noise_y=self.std_y).to(self.device)
                    self.model_curr.load_state_dict(copy.deepcopy(self.start_model.state_dict()))

                    indices = np.arange(n_x)
                    np.random.shuffle(indices)
                    blocks = np.array_split(indices, N)

                    self.record['config'][s] = {
                        'lr_x': eta_x, 'lr_y': eta_y,
                        'M_x': M_x, 'M_y': M_y, 'K': K, 'N': N, 'T': T,
                        'L': tilde_L, 'mu': mu_eff, 'eps': eps,
                        'sigma_x': sigma_x, 'sigma_y': sigma_y,
                        'tilde_sigma_x': tilde_sigma_x, 'tilde_sigma_y': tilde_sigma_y,
                        'method': method, 'contraction': ell,
                        'C_x': C_x, 'C_y': C_y,
                        'pjx': self.projection_x, 'pjy': self.projection_y,
                    }

                    k_tilde = k_tildes[t]
                    output_S = float('inf')
                    output_state = None

                    for k in range(K):
                        self.compute_separate_grads(self.model_curr, M_x, M_y)
                        chosen_block = random.choice(blocks)

                        self._save_iterates_info(s, eta_x, eta_y, chosen_block)
                        self.record['lr_x'][s].append(eta_x)
                        self.record['lr_y'][s].append(eta_y)
                        self.record['L(large)'][s].append(tilde_L)

                        if self.is_show_result and self.record['iter'][s] % self.freq == 0:
                            self.show_result(s, None, sim_done=False)

                        if k == k_tilde:
                            gx_sq, gy_sq = self.compute_grad_mapping_norm(
                                self.model_curr, eta_x, eta_y)
                            output_S = gx_sq + gy_sq
                            output_state = copy.deepcopy(self.model_curr.state_dict())

                        if kernal == 'GDA':
                            self.sgda_b_step(self.model_curr, eta_x, eta_y, chosen_block)
                        elif kernal == 'AGDA':
                            self.agda_b_step(self.model_curr, eta_x, eta_y, chosen_block, M_y)

                        self.record['total_sample_complexity'][s] += M_x + M_y
                        self.record['total_oracle_complexity'][s] += (M_x + M_y) / N
                        self.record['total_iter'][s] += 1
                        self.record['total_epoch'][s] += (M_x + M_y) / self.data_number_in_each_epoch

                        self.record['sample_complexity'][s] += M_x + M_y
                        self.record['oracle_complexity'][s] += (M_x + M_y) / N
                        self.record['iter'][s] += 1
                        self.record['epoch'][s] += (M_x + M_y) / self.data_number_in_each_epoch

                        check_temp = sum(torch.norm(param.data) ** 2
                                         for name, param in self.model_curr.named_parameters()
                                         if name != 'dual_y')
                        if check_temp > 1e32 or torch.isnan(torch.norm(self.model_curr.dual_y)):
                            print(f'    [t={t}] Divergence at k={k}, aborting this run')
                            output_S = float('inf')
                            break

                    run_results.append({
                        'S': output_S, 's': s, 'output_state': output_state,
                    })

                # --- Phase 1: Eq (31) stopping condition ---
                min_norm_square_sto_grad = min([
                    self.record['norm_square_sto_grad_x'][sim * T + tt][-1]
                    + self.record['norm_square_sto_grad_y'][sim * T + tt][-1]
                    for tt in range(T)
                    if self.record['norm_square_sto_grad_x'][sim * T + tt]
                ]) if any(self.record['norm_square_sto_grad_x'][sim * T + tt] for tt in range(T)) else float('inf')

                t_star = min(range(T), key=lambda i: run_results[i]['S'])
                best = run_results[t_star]

                diverged = best['output_state'] is None or best['S'] == float('inf')

                if not diverged:
                    self.model_curr.load_state_dict(best['output_state'])
                    y_opt_k = self.maximizer_solver(start=self.model_curr, lr_y=self.maxsolver_step)
                    self.model_curr.dual_y.data = y_opt_k.clone()
                    Phi_k = self.model_curr.loss(self.data, full_batch, self.targets).item()

                    lcondition = min_norm_square_sto_grad
                    denom = 1.0 - lr_y * self.mu_y if lr_y * self.mu_y != 1.0 else 1e-6
                    rcondition = (
                        4.0 * N / lr_x * (max(0, F_0_val - Phi_k) + 6.0 * rho * self.mu_y * delta_val)
                        + 4.0 * K / b_eff * (
                            sigma_x ** 2
                            + (1.0 + 6.0 * (2.0 - lr_y * self.mu_y) / lr_y / self.mu_y / denom) * sigma_y ** 2
                        )
                    ) / K

                    print(f'  Eq-31 check: lcondition={lcondition:.6e}, rcondition={rcondition:.6e}, '
                          f'Phi0={F_0_val:.4f}, Phik={Phi_k:.4f}')

                    if lcondition <= rcondition:
                        if sigma_known:
                            found = True
                            print(f'  sigma_known: Eq-31 passed at contraction {ell}, '
                                  f'accepting (no variance test)')
                            break
                        # --- Phase 2: Variance test (Bessel factors use M_x, M_y) ---
                        variance_test_c = 0.5
                        b_prep = min(max(M_x, M_y, b_for_est), self.total_number_data)
                        data_by_batch_v, target_by_batch_v, batch_index_v = self.prepare_batch(
                            self.model_curr, b_prep)
                        n_v = int(b_prep if data_by_batch_v is None else data_by_batch_v.shape[0])
                        bx_use = max(min(M_x, n_v), 1)
                        by_use = max(min(M_y, n_v), 1)
                        b_y_kw = by_use if by_use != bx_use else None
                        est_var_x, est_var_y = estimate_sigma(
                            self.model_curr, data_by_batch_v, target_by_batch_v, batch_index_v,
                            bx_use, b_y=b_y_kw)

                        lhs_x = (1.0 - 1.0 / max(M_x, 1)) * float(est_var_x)
                        lhs_y = (1.0 - 1.0 / max(M_y, 1)) * float(est_var_y)
                        rhs_scale = 1.0 + variance_test_c
                        rhs_x = rhs_scale * tilde_sigma_x ** 2
                        rhs_y = rhs_scale * tilde_sigma_y ** 2

                        print(f'  Variance test: (1-1/{M_x})*var_x={lhs_x:.4e} vs {rhs_scale}*tilde_sigma_x^2={rhs_x:.4e}, '
                              f'(1-1/{M_y})*var_y={lhs_y:.4e} vs {rhs_scale}*tilde_sigma_y^2={rhs_y:.4e}')

                        if lhs_x <= rhs_x and lhs_y <= rhs_y:
                            found = True
                            print(f'  Stopping condition met at contraction {ell}! '
                                  f'lcondition={lcondition:.6e}, rcondition={rcondition:.6e}')
                            break
                        else:
                            print(f'  Variance test failed, full contraction')
                    else:
                        print(f'  Eq-31 failed, full contraction')
                else:
                    print(f'  Diverged, full contraction')

                # Full contraction: L, mu, sigma, tilde_sigma all update
                tilde_L = tilde_L / gamma
                if not mu_known:
                    tilde_mu = tilde_mu * gamma
                if not sigma_known:
                    sigma_x = sigma_x / gamma
                    sigma_y = sigma_y / gamma
                    tilde_sigma_x = tilde_sigma_x / gamma
                    tilde_sigma_y = tilde_sigma_y / gamma

            if not found:
                print(f'Simulation {init_sim}: stopping condition NOT met after {max_contraction} contractions')

            if self.is_show_result:
                self.show_result(best['s'], None, sim_done=True)

        self.record = self.pickbestParal(T)

        if self.is_save_data:
            if self.model_type == 'Q':
                foo = self.start_model.name
                if self.toymodel:
                    foo += '_toy'
                save_kappa = self.kappa
            else:
                foo = self.data_name
                save_kappa = 1
            n_sim_in_path = self._line_search_full_sim_count
            current_time = datetime.now().strftime("%Y%m%d")
            folder_path = (f'./result_data/updated_{foo}_muy_{self.mu_y}'
                           f'_kappa_{save_kappa}_sim_{n_sim_in_path}_{current_time}')
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)
            file_name = folder_path + '/' + method
            with open(file_name, "wb") as fp:
                pickle.dump(self.record, fp)

        return self.record

    def _save_iterates_info(self, s, lr_x, lr_y, chosen_block):
        """Record counters, stochastic/full gradient norms, primalF, loss, acc.

        Matches Optimizer.py save_iterates_info exactly.
        """
        for name in ['iter', 'epoch', 'oracle_complexity', 'sample_complexity']:
            self.record[name + '_counter'][s].append(self.record[name][s])
            self.record['total_' + name + '_counter'][s].append(self.record['total_' + name][s])

        # Stochastic gradient norms (from current mini-batch gradients, on chosen_block)
        flattened_x = torch.cat([param.data.clone().flatten()
                                 for name, param in self.model_curr.named_parameters()
                                 if name != 'dual_y'])
        flattened_x_grad = torch.cat([param.grad.data.clone().flatten()
                                      for name, param in self.model_curr.named_parameters()
                                      if name != 'dual_y'])
        if self.projection_x:
            proj_center = flattened_x[chosen_block] - lr_x * flattened_x_grad[chosen_block]
            flattened_x_new = torch.tensor(
                pj_x(proj_center.cpu().detach().numpy()),
                dtype=torch.float64, device=self.device)
            grad_x_sto = torch.norm(1.0 / lr_x * (flattened_x_new - flattened_x[chosen_block])).item() ** 2
        else:
            grad_x_sto = torch.norm(flattened_x_grad[chosen_block]).item() ** 2

        grad_y_sto = 0.0
        for name, param in self.model_curr.named_parameters():
            if name == 'dual_y':
                if self.projection_y:
                    proj_center = param.data.clone() + lr_y * param.grad.data.clone()
                    y_new = torch.tensor(
                        pj_y(proj_center.cpu().detach().numpy()),
                        dtype=torch.float64, device=self.device)
                    y_new = 1.0 / lr_y * (y_new.clone() - param.data.clone())
                    grad_y_sto = torch.norm(y_new).item() ** 2
                else:
                    grad_y_sto = torch.norm(param.grad.data).item() ** 2
        self.record['norm_square_sto_grad_x'][s].append(grad_x_sto)
        self.record['norm_square_sto_grad_y'][s].append(grad_y_sto)

        # Full gradient: primalF, loss, acc, full gradient norms
        full_batch = torch.arange(self.total_number_data).to(self.device)

        self.model_copy.load_state_dict(self.model_curr.state_dict())
        self.model_copy.dual_y.data = self.maximizer_solver(start=self.model_copy, lr_y=self.maxsolver_step)
        primalF = self.model_copy.loss(self.data, full_batch, self.targets)
        self.record['primalF'][s].append(primalF.item())

        self.model_copy.load_state_dict(self.model_curr.state_dict())
        self.model_copy.zero_grad()
        loss = self.model_copy.loss(self.data, full_batch, self.targets)
        loss.backward()
        self.record['loss'][s].append(loss.item())
        self.record['acc'][s].append(
            torch.sum(self.model_copy.predict(self.data) == self.targets).item()
            / self.total_number_data)

        flattened_x = torch.cat([param.data.clone().flatten()
                                 for name, param in self.model_copy.named_parameters()
                                 if name != 'dual_y'])
        flattened_grad = torch.cat([param.grad.data.clone().flatten()
                                    for name, param in self.model_copy.named_parameters()
                                    if name != 'dual_y'])
        if self.projection_x:
            proj_center = flattened_x[chosen_block] - lr_x * flattened_grad[chosen_block]
            flattened_x_new = torch.tensor(
                pj_x(proj_center.cpu().detach().numpy()),
                dtype=torch.float64, device=self.device)
            grad_x_full = torch.norm(1.0 / lr_x * (flattened_x_new - flattened_x[chosen_block])).item() ** 2
        else:
            grad_x_full = torch.norm(flattened_grad[chosen_block]).item() ** 2

        grad_y_full = 0.0
        for name, param in self.model_copy.named_parameters():
            if name == 'dual_y':
                if self.projection_y:
                    proj_center = param.data.clone() + lr_y * param.grad.data.clone()
                    y_new = torch.tensor(
                        pj_y(proj_center.cpu().detach().numpy()),
                        dtype=torch.float64, device=self.device)
                    y_new = 1.0 / lr_y * (y_new.clone() - param.data.clone())
                    grad_y_full = torch.norm(y_new).item() ** 2
                else:
                    grad_y_full = torch.norm(param.grad.data).item() ** 2
        self.record['norm_square_full_grad_x'][s].append(grad_x_full)
        self.record['norm_square_full_grad_y'][s].append(grad_y_full)


    def maximizer_solver(self, start, lr_y=None, b=None, tol=None, max_iter=1e5):
        from torch import optim
        import time
        s = time.time()
        if not lr_y:
            lr_y = min(1, self.maxsolver_step)
        if not b:
            b = self.maxsolver_b
        if not tol:
            tol = self.maxsolver_tol

        Model = call_model(self.model_type)
        model_tmp = Model(data_size=self.data_size, mu_y=self.mu_y, kappa=self.kappa,
                          device=self.device, injected_noise_x=self.std_x,
                          injected_noise_y=self.std_y).to(self.device)
        model_tmp.load_state_dict(copy.deepcopy(start.state_dict()))
        data_loader_dumb = self.batchselect(model=model_tmp).to(self.device)
        batch_start = 0
        time_counter = 1

        if torch.norm(model_tmp.dual_y.data.clone()) ** 2 > 1e100 or \
                torch.isnan(torch.norm(model_tmp.dual_y.data.clone()) ** 2):
            print('maximizer initial point not valid!')

        for iter_count in range(int(max_iter)):
            if self.model_type != 'Q':
                if torch.sum(model_tmp.dual_y.flatten()[batch_start:batch_start + b]) <= self.y_sum_eps:
                    data_loader_dumb = self.batchselect()
                    batch_start = 0
                    continue
                elif batch_start + b <= len(data_loader_dumb):
                    batch_index = data_loader_dumb[batch_start:batch_start + b]
                    batch_start += b
                elif b >= len(data_loader_dumb):
                    batch_index = data_loader_dumb
                    batch_start = 0
                else:
                    data_loader_dumb = self.batchselect(model=model_tmp).to(self.device)
                    batch_start = 0
                    continue
            else:
                batch_index = torch.tensor([], device=self.device)

            if self.model_type == 'DRO':
                data_by_batch = torch.index_select(self.data, 0, index=batch_index)
                target_by_batch = torch.index_select(self.targets, 0, index=batch_index)
            else:
                data_by_batch = None
                target_by_batch = None

            if self.model_type == 'Q':
                y = model_tmp.exact_y_opt(None, None, None).clone()
                if self.projection_y:
                    y = torch.tensor(pj_y(y.cpu().detach().numpy()), device=self.device)
                return y

            for name, param in model_tmp.named_parameters():
                if name != 'dual_y':
                    param.requires_grad_(False)
            model_tmp.zero_grad()
            loss_tmp = -model_tmp.loss(data_by_batch, batch_index, target_by_batch)
            loss_tmp.backward()
            y_prev = model_tmp.dual_y.data.clone()

            for name, param in model_tmp.named_parameters():
                if name == 'dual_y':
                    if self.projection_y:
                        proj_center = param.data - lr_y * param.grad.data
                        param.data = torch.tensor(
                            pj_y(proj_center.cpu().detach().numpy()),
                            dtype=torch.float64).to(self.device)
                    else:
                        param.data = param.data - lr_y * param.grad.data

            if abs(sum(model_tmp.dual_y.data).item() - 1) > 1e-4:
                model_tmp.dual_y.data = torch.tensor(
                    pj_y(model_tmp.dual_y.data.cpu().detach().numpy()),
                    dtype=torch.float64).to(self.device)

            y_gap = torch.norm((model_tmp.dual_y.data.clone() - y_prev) / lr_y) ** 2

            if (time.time() - s) // 30 >= time_counter:
                time_counter += 1
                print(f"Warning: maximizer solver cost {(time.time() - s) // 30 * 0.5} min, gap={y_gap}")
            if y_gap < tol:
                return model_tmp.dual_y.data.clone()

        print('Failed to find optimal y')
        return model_tmp.dual_y.data.clone()

    def adaptive_maximizer_solver(self, start, eta_ratio=0.01, alpha=0.75,
                                  v_0=None,
                                  b=None, tol=None, max_iter=1e4,
                                  phi_tol=1e-6):
        """AdaGrad-based maximizer solver (Algorithm 4: Generalized AdaGrad).

        Minimizes -f(x,y) w.r.t. y (= maximizes f w.r.t. y) using adaptive LR:
            v_{t+1} = v_t + ||g_t||^2
            y_{t+1} = P_Y(y_t - eta / v_{t+1}^alpha * g_t)
        where g_t = grad_y(-f) = -grad_y(f).
        """
        import time
        s = time.time()
        if not b:
            b = self.maxsolver_b
        if not tol:
            tol = self.maxsolver_tol

        Model = call_model(self.model_type)
        model_tmp = Model(data_size=self.data_size, mu_y=self.mu_y, kappa=self.kappa,
                          device=self.device, injected_noise_x=self.std_x,
                          injected_noise_y=self.std_y).to(self.device)
        model_tmp.load_state_dict(copy.deepcopy(start.state_dict()))

        Phi_exact = None
        if self.model_type == 'Q':
            y_exact = model_tmp.exact_y_opt(None, None, None).clone()
            if self.projection_y:
                y_exact = torch.tensor(pj_y(y_exact.cpu().detach().numpy()),
                                       device=self.device)
            saved_y = model_tmp.dual_y.data.clone()
            model_tmp.dual_y.data = y_exact.clone()
            Phi_exact = model_tmp.loss(None, None, None).item()

            model_tmp.dual_y.data = torch.zeros_like(model_tmp.dual_y)
            Phi_init = model_tmp.loss(None, None, None).item()
            print(f"  [adaptive_max_solver] y_exact range: [{y_exact.min().item():.2f}, {y_exact.max().item():.2f}], "
                  f"||y_exact||={torch.norm(y_exact).item():.2f}")
            print(f"  [adaptive_max_solver] Phi_exact={Phi_exact:.8f}, Phi_init(y=0)={Phi_init:.8f}, "
                  f"gap={abs(Phi_exact - Phi_init):.6e}")

        if self.model_type != 'Q':
            data_loader_dumb = self.batchselect(model=model_tmp).to(self.device)
            batch_start = 0
        time_counter = 1

        if v_0 is None:
            for name, param in model_tmp.named_parameters():
                if name != 'dual_y':
                    param.requires_grad_(False)
            model_tmp.zero_grad()
            if self.model_type == 'Q':
                loss_cal = model_tmp.loss(None, None, None)
                (-loss_cal).backward()
            else:
                batch_idx = torch.arange(min(b, self.total_number_data)).to(self.device)
                data_cal = torch.index_select(self.data, 0, index=batch_idx)
                target_cal = torch.index_select(self.targets, 0, index=batch_idx)
                loss_cal = -model_tmp.loss(data_cal, batch_idx, target_cal)
                loss_cal.backward()
            v_0 = torch.norm(model_tmp.dual_y.grad.data).item() ** 2
            model_tmp.zero_grad()
            for name, param in model_tmp.named_parameters():
                param.requires_grad_(True)
        eta = eta_ratio * v_0
        init_lr = eta / (v_0 ** alpha)
        print(f"  [adaptive_max_solver] v_0={v_0:.4e}, eta_ratio={eta_ratio}, "
              f"eta={eta:.4e}, init_lr={init_lr:.4f}")

        v = float(v_0)
        history = {'y_gap': [], 'rel_change': [], 'lr': [], 'v': [],
                   'grad_norm': [], 'phi_diff': [], 'y_star_dist': []}

        for iter_count in range(int(max_iter)):
            if self.model_type == 'Q':
                for name, param in model_tmp.named_parameters():
                    if name != 'dual_y':
                        param.requires_grad_(False)
                model_tmp.zero_grad()
                loss = model_tmp.loss(None, None, None)
                epsy = sum(2 * (torch.rand_like(model_tmp.dual_y) - 0.5) * model_tmp.std_y
                           for _ in range(b)) / b
                loss2 = -(loss + model_tmp.dual_y.T @ epsy)
                loss2.backward()
            else:
                if torch.sum(model_tmp.dual_y.flatten()[
                             data_loader_dumb[batch_start:batch_start + b]]) <= self.y_sum_eps:
                    data_loader_dumb = self.batchselect()
                    batch_start = 0
                    continue
                elif batch_start + b <= len(data_loader_dumb):
                    batch_index = data_loader_dumb[batch_start:batch_start + b]
                    batch_start += b
                elif b >= len(data_loader_dumb):
                    batch_index = data_loader_dumb
                    batch_start = 0
                else:
                    data_loader_dumb = self.batchselect(model=model_tmp).to(self.device)
                    batch_start = 0
                    continue

                data_by_batch = torch.index_select(self.data, 0, index=batch_index)
                target_by_batch = torch.index_select(self.targets, 0, index=batch_index)

                for name, param in model_tmp.named_parameters():
                    if name != 'dual_y':
                        param.requires_grad_(False)
                model_tmp.zero_grad()
                loss_tmp = -model_tmp.loss(data_by_batch, batch_index, target_by_batch)
                loss_tmp.backward()

            y_prev = model_tmp.dual_y.data.clone()
            grad_y = model_tmp.dual_y.grad.data.clone()

            v = v + torch.norm(grad_y).item() ** 2
            adaptive_lr = eta / (v ** alpha)

            for name, param in model_tmp.named_parameters():
                if name == 'dual_y':
                    if self.projection_y:
                        proj_center = param.data - adaptive_lr * grad_y
                        param.data = torch.tensor(
                            pj_y(proj_center.cpu().detach().numpy()),
                            dtype=torch.float64).to(self.device)
                    else:
                        param.data = param.data - adaptive_lr * grad_y

            if self.model_type != 'Q' and abs(sum(model_tmp.dual_y.data).item() - 1) > 1e-4:
                model_tmp.dual_y.data = torch.tensor(
                    pj_y(model_tmp.dual_y.data.cpu().detach().numpy()),
                    dtype=torch.float64).to(self.device)

            y_gap = torch.norm((model_tmp.dual_y.data.clone() - y_prev) / adaptive_lr) ** 2

            y_diff_norm = torch.norm(model_tmp.dual_y.data - y_prev).item()
            y_prev_norm = torch.norm(y_prev).item()
            rel_change = y_diff_norm / y_prev_norm if y_prev_norm > 0 else float('inf')
            grad_norm = torch.norm(grad_y).item()

            history['y_gap'].append(y_gap.item() if torch.is_tensor(y_gap) else y_gap)
            history['rel_change'].append(rel_change)
            history['lr'].append(adaptive_lr)
            history['v'].append(v)
            history['grad_norm'].append(grad_norm)

            if self.model_type == 'Q' and Phi_exact is not None and (iter_count + 1) % 500 == 0:
                Phi_curr = model_tmp.loss(None, None, None).item()
                phi_diff = abs(Phi_curr - Phi_exact)
                y_norm = torch.norm(model_tmp.dual_y.data).item()
                y_diff = torch.norm(model_tmp.dual_y.data - y_exact).item()
                y_exact_norm = torch.norm(y_exact).item()
                rel_err = y_diff / y_exact_norm if y_exact_norm > 0 else float('inf')
                history['phi_diff'].append((iter_count + 1, phi_diff))
                history['y_star_dist'].append((iter_count + 1, y_diff))
                print(f"  [adaptive_max_solver] iter={iter_count + 1}, "
                      f"|Phi-Phi_exact|={phi_diff:.6e}, Phi_curr={Phi_curr:.8f}, "
                      f"y_gap={y_gap:.6e}, ||y||={y_norm:.4f}, "
                      f"||y-y*||={y_diff:.4f}, ||y-y*||/||y*||={rel_err:.6e}, "
                      f"lr={adaptive_lr:.6e}, v={v:.4e}, "
                      f"rel_change={rel_change:.6e}")
                if phi_diff < phi_tol:
                    print(f"  [adaptive_max_solver] Phi converged at iter={iter_count + 1}, "
                          f"|Phi_adaptive - Phi_exact|={phi_diff:.6e}")
                    torch.save(history, f'adaptive_max_history_{self.model_type}_{self.kappa}.pt')
                    return model_tmp.dual_y.data.clone()
            elif self.model_type != 'Q':
                if (iter_count + 1) % 10000 == 0 or iter_count < 5:
                    print(f"  [adaptive_max_solver] iter={iter_count + 1}, y_gap={y_gap:.6e}, "
                          f"v={v:.4f}, adaptive_lr={adaptive_lr:.6e}, "
                          f"||grad_y||={torch.norm(grad_y).item():.6e}, "
                          f"rel_change={rel_change:.6e}")
                if y_gap < tol:
                    print(f"  [adaptive_max_solver] converged at iter={iter_count + 1}, y_gap={y_gap:.6e}")
                    torch.save(history, f'adaptive_max_history_{self.model_type}_{self.kappa}.pt')
                    return model_tmp.dual_y.data.clone()

            if (time.time() - s) // 30 >= time_counter:
                time_counter += 1
                if self.model_type == 'Q' and Phi_exact is not None:
                    Phi_now = model_tmp.loss(None, None, None).item()
                    print(f"  [adaptive_max_solver] {(time.time() - s) // 30 * 0.5:.1f} min, "
                          f"iter={iter_count + 1}, y_gap={y_gap:.6e}, "
                          f"|Phi-Phi_exact|={abs(Phi_now - Phi_exact):.6e}, "
                          f"Phi_curr={Phi_now:.6f}")
                else:
                    print(f"Warning: adaptive maximizer solver cost "
                          f"{(time.time() - s) // 30 * 0.5} min, y_gap={y_gap}")

        if self.model_type == 'Q' and Phi_exact is not None:
            Phi_final = model_tmp.loss(None, None, None).item()
            print(f'Adaptive maximizer solver: max_iter reached, '
                  f'|Phi - Phi_exact|={abs(Phi_final - Phi_exact):.6e}')
        else:
            print(f'Adaptive maximizer solver: Failed after {int(max_iter)} iters, y_gap={y_gap:.6e}')
        torch.save(history, f'adaptive_max_history_{self.model_type}_{self.kappa}.pt')
        print(f'  [adaptive_max_solver] history saved to adaptive_max_history_{self.model_type}_{self.kappa}.pt')
        return model_tmp.dual_y.data.clone()


    def optimizer(self, method, lr_x=None, lr_y=None, alpha=0.6, beta=0.4,
                  p=0, beta_vrlm=0.99, b0_vrlm=1000, b=None,
                  max_epoch=None, start=None, max_iter=None):
        self.reset_all()
        Model = call_model(self.model_type)
        if not b:
            b = self.b
        if not max_epoch:
            max_epoch = self.max_epoch
        if not max_iter:
            max_iter = self.max_iter

        N = 1
        flattened_x = torch.cat([param.flatten() for name, param in self.start_model.named_parameters()
                                 if name != 'dual_y'])
        indices = np.arange(flattened_x.shape[0])
        full_block = copy.deepcopy(indices)

        for s in range(self.sim_time):
            self.load_initial_model(s)
            self.reset_contraction(s)
            self.record['contraction_times'][s] += 1
            self.record['config'][s] = {
                'b': b, 'N': N, 'K': self.max_iter,
                'std_x': self.start_model.std_x, 'std_y': self.start_model.std_y,
                'method': method, 'pjx': self.projection_x, 'pjy': self.projection_y,
            }

            start = self.start_model
            self.model_curr = Model(data_size=self.data_size, mu_y=self.mu_y, kappa=self.kappa,
                                    device=self.device, injected_noise_x=self.std_x,
                                    injected_noise_y=self.std_y).to(self.device)
            self.model_curr.load_state_dict(copy.deepcopy(start.state_dict()))

            full_batch = torch.arange(self.total_number_data).to(self.device)
            data_loader_dumb = self.batchselect()
            batch_start = 0

            if method == 'VRLM':
                self.model_prev = Model(data_size=self.data_size, mu_y=self.mu_y, kappa=self.kappa,
                                        device=self.device, injected_noise_x=self.std_x,
                                        injected_noise_y=self.std_y).to(self.device)
                self.model_prev.load_state_dict(copy.deepcopy(start.state_dict()))
                b0 = b0_vrlm
                data_loader_dumb = self.batchselect()
                batch_index = data_loader_dumb[:b0]
                data_by_batch = torch.index_select(self.data, 0, index=batch_index)
                target_by_batch = torch.index_select(self.targets, 0, index=batch_index)
                self.model_curr.zero_grad()
                if self.model_type == 'Q':
                    epsx = torch.rand_like(self.model_curr.x) * self.model_curr.std_x
                    epsy = torch.rand_like(self.model_curr.dual_y) * self.model_curr.std_y
                    loss_init = self.model_curr.loss(data_by_batch, batch_index, target_by_batch) + self.model_curr.x.T @ epsx / b0 + self.model_curr.dual_y.T @ epsy / b0
                    loss_init.backward()
                    self.model_prev.zero_grad()
                    epsx = torch.rand_like(self.model_prev.x) * self.model_prev.std_x
                    epsy = torch.rand_like(self.model_prev.dual_y) * self.model_prev.std_y
                    loss_init_prev = self.model_prev.loss(data_by_batch, batch_index, target_by_batch) + self.model_prev.x.T @ epsx / b0 + self.model_prev.dual_y.T @ epsy / b0
                    loss_init_prev.backward()
                else:
                    computeGrad(self.model_curr, data_by_batch, target_by_batch, batch_index, b0)
                    computeGrad(self.model_prev, data_by_batch, target_by_batch, batch_index, b0)
                self.dx = [param.grad.data.clone() for name, param in self.model_curr.named_parameters() if name != 'dual_y']
                self.dy = [param.grad.data.clone() for name, param in self.model_curr.named_parameters() if name == 'dual_y']
                self.dx_prev = [param.grad.data.clone() for name, param in self.model_curr.named_parameters() if name != 'dual_y']
                self.dy_prev = [param.grad.data.clone() for name, param in self.model_curr.named_parameters() if name == 'dual_y']
                self.vx_vrlm = [param.grad.data.clone() for name, param in self.model_curr.named_parameters() if name != 'dual_y']
                self.vy_vrlm = [param.grad.data.clone() for name, param in self.model_curr.named_parameters() if name == 'dual_y']
                self.model_curr.zero_grad()
                self.model_prev.zero_grad()

            if method == 'TiAda':
                self.vx_tiada, self.vy_tiada = 1, 1

            if method == 'Smooth-AGDA':
                for name, param in self.model_curr.named_parameters():
                    if name != 'dual_y':
                        self.zt_Smooth_AGDA[name] = 0

            # Progress prints for baseline training (line_search does not use this loop).
            _opt_prog_iv = max(25, max(1, self.freq // 10))
            if self.is_show_result:
                print(
                    f'[optimizer {method}] start sim={s} max_iter={max_iter} '
                    f'print_every={_opt_prog_iv} iters (freq={self.freq})',
                    flush=True,
                )

            while True:
                if self.model_type != 'Q' and torch.sum(self.model_curr.dual_y.flatten()[data_loader_dumb[batch_start:batch_start + b]]) <= self.y_sum_eps:
                    data_loader_dumb = self.batchselect()
                    batch_start = 0
                    continue
                elif batch_start + b <= len(data_loader_dumb):
                    batch_index = data_loader_dumb[batch_start:batch_start + b]
                    batch_start += b
                elif b >= len(data_loader_dumb):
                    batch_index = data_loader_dumb
                    batch_start = 0
                else:
                    data_loader_dumb = self.batchselect()
                    batch_start = 0
                    continue

                data_by_batch = torch.index_select(self.data, 0, index=batch_index)
                target_by_batch = torch.index_select(self.targets, 0, index=batch_index)
                self.model_curr.zero_grad()
                if self.model_type == 'Q':
                    epsx = torch.rand_like(self.model_curr.x) * self.model_curr.std_x
                    epsy = torch.rand_like(self.model_curr.dual_y) * self.model_curr.std_y
                    loss = self.model_curr.loss(data_by_batch, batch_index, target_by_batch) + self.model_curr.x.T @ epsx / b + self.model_curr.dual_y.T @ epsy / b
                    loss.backward()
                else:
                    self.model_curr.loss(data_by_batch, batch_index, target_by_batch).backward()

                if method == 'VRLM':
                    self.model_prev.zero_grad()
                    if self.model_type == 'Q':
                        epsx = torch.rand_like(self.model_prev.x) * self.model_prev.std_x
                        epsy = torch.rand_like(self.model_prev.dual_y) * self.model_prev.std_y
                        loss_prev = self.model_prev.loss(data_by_batch, batch_index, target_by_batch) + self.model_prev.x.T @ epsx / b + self.model_prev.dual_y.T @ epsy / b
                        loss_prev.backward()
                    else:
                        self.model_prev.loss(data_by_batch, batch_index, target_by_batch).backward()
                    self.model_prev.load_state_dict(self.model_curr.state_dict())

                if method == 'TiAda':
                    self.save_iterates_info(s, batch_index,
                                            lr_x / math.pow(np.maximum(self.vx_tiada, self.vy_tiada), alpha),
                                            lr_y / math.pow(self.vy_tiada, beta),
                                            full_block)
                else:
                    self.save_iterates_info(s, batch_index, lr_x, lr_y, full_block)

                def SGDA(lx, ly):
                    for name, param in self.model_curr.named_parameters():
                        if name != 'dual_y':
                            if self.projection_x:
                                pc = param.data - lx * param.grad.data
                                param.data = torch.tensor(pj_x(pc.cpu().detach().numpy()), dtype=torch.float64).to(self.device).clone()
                            else:
                                param.data = param.data - lx * param.grad.data
                        else:
                            if self.projection_y:
                                pc = param.data + ly * param.grad.data
                                param.data = torch.tensor(pj_y(pc.cpu().detach().numpy()), dtype=torch.float64).to(self.device)
                            else:
                                param.data = param.data + ly * param.grad.data

                def ASGDA(lx, ly):
                    for name, param in self.model_curr.named_parameters():
                        if name == 'dual_y':
                            if self.projection_y:
                                pc = param.data + ly * param.grad.data
                                param.data = torch.tensor(pj_y(pc.cpu().detach().numpy()), dtype=torch.float64).to(self.device)
                            else:
                                param.data = param.data + ly * param.grad.data
                    self.model_curr.zero_grad()
                    if self.model_type == 'Q':
                        epsx = torch.rand_like(self.model_curr.x) * self.model_curr.std_x
                        epsy = torch.rand_like(self.model_curr.dual_y) * self.model_curr.std_y
                        loss = self.model_curr.loss(data_by_batch, batch_index, target_by_batch) + self.model_curr.x.T @ epsx / b + self.model_curr.dual_y.T @ epsy / b
                        loss.backward()
                    else:
                        computeGrad(self.model_curr, data_by_batch, target_by_batch, batch_index, b)
                    for name, param in self.model_curr.named_parameters():
                        if name != 'dual_y':
                            if self.projection_x:
                                pc = param.data - lx * param.grad.data
                                param.data = torch.tensor(pj_x(pc.cpu().detach().numpy()), dtype=torch.float64).to(self.device).clone()
                            else:
                                param.data = param.data - lx * param.grad.data

                def VRLM_step(lx, ly, beta_v):
                    id_x, id_y = 0, 0
                    self.dx_prev = copy.deepcopy(self.dx)
                    self.dy_prev = copy.deepcopy(self.dy)
                    for (name, param), param_prev in zip(self.model_curr.named_parameters(), self.model_prev.parameters()):
                        if name != 'dual_y':
                            self.dx[id_x] = param.grad.data + (1 - beta_v) * (self.dx[id_x] - param_prev.grad.data)
                            self.vx_vrlm[id_x] = self.vx_vrlm[id_x] + self.dx[id_x] - self.dx_prev[id_x]
                            id_x += 1
                        else:
                            self.dy[id_y] = param.grad.data + (1 - beta_v) * (self.dy[id_y] - param_prev.grad.data)
                            self.vy_vrlm[id_y] = self.dy[id_y]
                            id_y += 1
                    id_x, id_y = 0, 0
                    for name, param in self.model_curr.named_parameters():
                        if name != 'dual_y':
                            if self.projection_x:
                                pc = param.data - lx * self.vx_vrlm[id_x]
                                param.data = torch.tensor(pj_x(pc.cpu().detach().numpy()), dtype=torch.float64).to(self.device).clone()
                            else:
                                param.data = param.data - lx * self.vx_vrlm[id_x]
                            id_x += 1
                        else:
                            if self.projection_y:
                                pc = param.data + ly * self.vy_vrlm[id_y]
                                param.data = torch.tensor(pj_y(pc.cpu().detach().numpy()), dtype=torch.float64).to(self.device)
                            else:
                                param.data = param.data + ly * self.vy_vrlm[id_y]
                            id_y += 1

                def Smooth_AGDA_step(lx, ly, p_val, beta_val):
                    for name, param in self.model_curr.named_parameters():
                        if name != 'dual_y':
                            if self.projection_x:
                                pc = param.data - lx * param.grad.data - lx * p_val * (param.data - self.zt_Smooth_AGDA[name])
                                param.data = torch.tensor(pj_x(pc.cpu().detach().numpy()), dtype=torch.float64).to(self.device).clone()
                            else:
                                param.data = param.data - lx * param.grad.data - lx * p_val * (param.data - self.zt_Smooth_AGDA[name])
                            temp = self.zt_Smooth_AGDA[name] + beta_val * (param.data - self.zt_Smooth_AGDA[name])
                            self.zt_Smooth_AGDA[name] = temp.clone()
                    self.model_curr.zero_grad()
                    if self.model_type == 'Q':
                        epsx = torch.rand_like(self.model_curr.x) * self.model_curr.std_x
                        epsy = torch.rand_like(self.model_curr.dual_y) * self.model_curr.std_y
                        loss = self.model_curr.loss(data_by_batch, batch_index, target_by_batch) + self.model_curr.x.T @ epsx / b + self.model_curr.dual_y.T @ epsy / b
                        loss.backward()
                    else:
                        computeGrad(self.model_curr, data_by_batch, target_by_batch, batch_index, b)
                    for name, param in self.model_curr.named_parameters():
                        if name == 'dual_y':
                            if self.projection_y:
                                pc = param.data + ly * param.grad.data
                                param.data = torch.tensor(pj_y(pc.cpu().detach().numpy()), dtype=torch.float64).to(self.device)
                            else:
                                param.data = param.data + ly * param.grad.data

                if method == 'GDA':
                    SGDA(lr_x, lr_y)
                elif method == 'AGDA':
                    ASGDA(lr_x, lr_y)
                elif method == 'TiAda':
                    self.vx_tiada += self.record['norm_square_sto_grad_x'][s][-1]
                    self.vy_tiada += self.record['norm_square_sto_grad_y'][s][-1]
                    lr_x_t = lr_x / math.pow(np.maximum(self.vx_tiada, self.vy_tiada), alpha)
                    lr_y_t = lr_y / math.pow(self.vy_tiada, beta)
                    SGDA(lr_x_t, lr_y_t)
                elif method == 'Smooth-AGDA':
                    Smooth_AGDA_step(lr_x, lr_y, p, beta)
                elif method == 'VRLM':
                    VRLM_step(lr_x, lr_y, beta_vrlm)
                    self.model_prev.zero_grad()

                self.model_curr.zero_grad()
                if method == 'TiAda':
                    self.record['lr_x'][s].append(lr_x_t)
                    self.record['lr_y'][s].append(lr_y_t)
                else:
                    self.record['lr_x'][s].append(lr_x)
                    self.record['lr_y'][s].append(lr_y)

                if self.record['iter'][s] >= self.max_iter:
                    break

                if method == 'VRLM' and self.record['iter'][s] == 0:
                    sc = b0_vrlm
                else:
                    sc = b
                self.record['total_sample_complexity'][s] += sc
                self.record['total_oracle_complexity'][s] += sc / N
                self.record['total_iter'][s] += 1
                self.record['total_epoch'][s] += sc / self.data_number_in_each_epoch
                self.record['sample_complexity'][s] += sc
                self.record['oracle_complexity'][s] += sc / N
                self.record['iter'][s] += 1
                self.record['epoch'][s] += sc / self.data_number_in_each_epoch

                if self.is_show_result and self.record['iter'][s] % _opt_prog_iv == 0:
                    ls, ac = self.record['loss'][s], self.record['acc'][s]
                    lo = ls[-1] if ls else float('nan')
                    aa = ac[-1] if ac else float('nan')
                    pf = self.record['primalF'][s][-1] if self.record['primalF'][s] else float('nan')
                    print(
                        f'[optimizer {method}] iter={self.record["iter"][s]}/{max_iter} '
                        f'loss={lo:.6f} acc={aa:.4f} primalF={pf:.6f}',
                        flush=True,
                    )

            self.show_result(s, batch_index, sim_done=True)
            if self.is_save_data:
                if self.model_type == 'Q':
                    foo = self.start_model.name
                    if self.toymodel:
                        foo += '_toy'
                    save_kappa = self.kappa
                else:
                    foo = self.data_name
                    save_kappa = 1
                folder_path = (
                    f'./result_data/{foo}_muy_{self.mu_y}'
                    f'_kappa_{save_kappa}_b_{self.b}'
                )
                if not os.path.exists(folder_path):
                    os.makedirs(folder_path)
                file_name = folder_path + '/' + method
                with open(file_name, "wb") as fp:
                    pickle.dump(self.record, fp)

    def batchselect(self, model=None):
        if not self.optimize_batch:
            return torch.randperm(self.total_number_data).to(self.device)
        if not model:
            model = self.model_curr
        x = model.dual_y.flatten()
        positive_indices = torch.nonzero(x > 0).view(-1)
        foo = torch.randperm(positive_indices.size(0)).to(self.device)
        positive_indices = positive_indices[foo]
        other_indices = torch.nonzero(x <= 0).view(-1)
        l = positive_indices.shape[0] - positive_indices.shape[0] // 30
        combined_indices = torch.cat((positive_indices[:l], other_indices, positive_indices[l:]))
        return combined_indices

    def save_iterates_info(self, s, batch, lr_x, lr_y, chosen_block=None, gx=None, gy=None):
        for name in ['iter', 'epoch', 'oracle_complexity', 'sample_complexity']:
            self.record[name + '_counter'][s].append(self.record[name][s])
            self.record['total_' + name + '_counter'][s].append(self.record['total_' + name][s])

        grad_x_tmp = 0
        grad_y_tmp = 0
        flattened_x = torch.cat([param.data.clone().flatten() for name, param in self.model_curr.named_parameters() if name != 'dual_y'])
        flattened_x_grad = torch.cat([param.grad.data.clone().flatten() for name, param in self.model_curr.named_parameters() if name != 'dual_y'])

        if self.projection_x:
            projection_center = flattened_x[chosen_block] - lr_x * flattened_x_grad[chosen_block]
            flattened_x_new = torch.tensor(pj_x(projection_center.cpu().detach().numpy()), dtype=torch.float64, device=self.device)
            grad_x_tmp = torch.norm(1 / lr_x * (flattened_x_new - flattened_x[chosen_block])).item() ** 2
        else:
            grad_x_tmp = torch.norm(flattened_x_grad[chosen_block]).item() ** 2

        for name, param in self.model_curr.named_parameters():
            if name == 'dual_y':
                if self.projection_y:
                    projection_center = param.data.clone() + lr_y * param.grad.data.clone()
                    y_new = torch.tensor(pj_y(projection_center.cpu().detach().numpy()), dtype=torch.float64, device=self.device)
                    y_new = 1 / lr_y * (y_new.clone() - param.data.clone())
                    grad_y_tmp += torch.norm(y_new).item() ** 2
                else:
                    grad_y_tmp += torch.norm(param.grad.data).item() ** 2
        self.record['norm_square_sto_grad_x'][s].append(grad_x_tmp)
        self.record['norm_square_sto_grad_y'][s].append(grad_y_tmp)

        full_batch = torch.arange(self.total_number_data).to(self.device)
        self.model_copy.load_state_dict(self.model_curr.state_dict())
        self.model_copy.dual_y.data = self.maximizer_solver(
            start=self.model_copy, lr_y=self.maxsolver_step)
        primalF = self.model_copy.loss(self.data, full_batch, self.targets)
        self.record['primalF'][s].append(primalF.item())

        self.model_copy.load_state_dict(self.model_curr.state_dict())
        self.model_copy.zero_grad()
        loss = self.model_copy.loss(self.data, full_batch, self.targets)
        loss.backward()
        self.record['loss'][s].append(loss.item())
        self.record['acc'][s].append(
            torch.sum(self.model_copy.predict(self.data) == self.targets).item() / self.total_number_data)

        grad_x_tmp = 0
        grad_y_tmp = 0
        flattened_x = torch.cat([param.data.clone().flatten() for name, param in self.model_copy.named_parameters() if name != 'dual_y'])
        flattened_grad = torch.cat([param.grad.data.clone().flatten() for name, param in self.model_copy.named_parameters() if name != 'dual_y'])

        if self.projection_x:
            projection_center = flattened_x[chosen_block] - lr_x * flattened_grad[chosen_block]
            flattened_x_new = torch.tensor(pj_x(projection_center.cpu().detach().numpy()), dtype=torch.float64, device=self.device)
            grad_x_tmp = torch.norm(1 / lr_x * (flattened_x_new - flattened_x[chosen_block])).item() ** 2
        else:
            grad_x_tmp = torch.norm(flattened_grad[chosen_block]).item() ** 2

        for name, param in self.model_copy.named_parameters():
            if name == 'dual_y':
                if self.projection_y:
                    projection_center = param.data.clone() + lr_y * param.grad.data.clone()
                    y_new = torch.tensor(pj_y(projection_center.cpu().detach().numpy()), dtype=torch.float64, device=self.device)
                    y_new = 1 / lr_y * (y_new.clone() - param.data.clone())
                    grad_y_tmp += torch.norm(y_new).item() ** 2
                else:
                    grad_y_tmp += torch.norm(param.grad.data).item() ** 2
        self.record['norm_square_full_grad_x'][s].append(grad_x_tmp)
        self.record['norm_square_full_grad_y'][s].append(grad_y_tmp)

    def show_result(self, s, batch_index, sim_done=False):
        method = self.record['config'][s].get('method', 'unknown')
        if sim_done:
            foo = self.record['contraction_times'][s]
            print(f'=================================================================================================', flush=True)
            print(f'================={s + 1}th sim done! method:{method}. contraction:{foo}=================', flush=True)
        else:
            print(f'-----------------------------------------------------------------------------------------------', flush=True)
        print('Total Complexity:', flush=True)
        print('iter:', self.record['total_iter'][s], 'epoch:', self.record['total_epoch'][s],
              'OC:', self.record['total_oracle_complexity'][s], 'SC:', self.record['total_sample_complexity'][s],
              flush=True)
        if self.record['acc'][s]:
            print('Iterates Info:', flush=True)
            print('acc:', self.record['acc'][s][-1], ', loss:', self.record['loss'][s][-1],
                  ', primalF:', self.record['primalF'][s][-1], flush=True)
        if self.record['norm_square_sto_grad_x'][s]:
            print('||sto grad_x||^2:', self.record['norm_square_sto_grad_x'][s][-1],
                  '||sto grad_y||^2:', self.record['norm_square_sto_grad_y'][s][-1], flush=True)
        if self.record['norm_square_full_grad_x'][s]:
            print('||true grad_x||^2:', self.record['norm_square_full_grad_x'][s][-1],
                  '||true grad_y||^2:', self.record['norm_square_full_grad_y'][s][-1], flush=True)
        print(self.record['config'][s], flush=True)
        if sim_done:
            print(f'=================================================================================================\n', flush=True)
        else:
            print(f'-----------------------------------------------------------------------------------------------\n', flush=True)
