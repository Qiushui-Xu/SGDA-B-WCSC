import pickle
import torch
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from ALG.Utils import *
import numpy as np
from datetime import datetime
import os

DATA_LIMIT = 5000
PLOT_LIMIT = 3000


def _shortest_nonempty(series_list):
    """Pick the shortest non-empty trajectory; min(..., key=len) would pick [] if any run failed."""
    ok = [s for s in series_list if len(s) > 0]
    if not ok:
        return None
    return min(ok, key=len)


MASK_TRAJECTORY_OUTLIER_POINTS = True
PRIMALF_OUTLIER_THRESHOLD = 1.0


def _series_to_numpy_flat(seq):
    if hasattr(seq, 'detach'):
        seq = seq.detach().cpu().numpy()
    a = np.asarray(seq, dtype=np.float64).reshape(-1)
    return a


def _primalf_outlier_mask(primal):
    if not MASK_TRAJECTORY_OUTLIER_POINTS:
        return None
    arr = np.array([_series_to_numpy_flat(row) for row in primal], dtype=np.float64)
    if arr.ndim != 2:
        return None
    return (~np.isfinite(arr)) | (arr > PRIMALF_OUTLIER_THRESHOLD)


def _mask_points_by_primalf(y, primalf_mask, alg_name, plot_part):
    """
    Keep every trajectory, but hide points where the corresponding primalF is bad.
    Bad VRLM points are defined by the absolute threshold primalF > 100, plus
    non-finite values and non-positive values on log-scale plots.
    """
    if not MASK_TRAJECTORY_OUTLIER_POINTS or alg_name != 'VRLM' or primalf_mask is None:
        return y

    if plot_part in {'acc', 'lr_x', 'lr_y'}:
        return y

    arr = np.array([_series_to_numpy_flat(row) for row in y], dtype=np.float64)
    if arr.ndim != 2:
        return y

    bad = ~np.isfinite(arr)
    if primalf_mask.shape == arr.shape:
        bad |= primalf_mask
    if plot_part in {'x', 'y', 'z', 'loss', 'primalF'}:
        bad |= arr <= 0

    masked_count = int(np.sum(bad))
    if masked_count:
        print(f'  {alg_name} {plot_part}: masked {masked_count} points by primalF>{PRIMALF_OUTLIER_THRESHOLD:g}/non-finite/log invalid')
    arr[bad] = np.nan
    return [row.tolist() for row in arr]

# Single result folder for baselines and SGDA-B updated runs
UNIFIED_RESULT_DIR = './result_data/updated_msrun_gisette_muy_0.01_kappa_1_sim_10_20260501'

for mu_y in [0.01]:
    data_name = 'gisette' + '_muy_' + str(mu_y) + f'_kappa_{1}_b_{200}'
    data_path = f'./result_data/{data_name}'
    data_path_new = f'./result_data/tilde_sigma_new_{data_name}'
    data_path_baseline_ms = UNIFIED_RESULT_DIR
    updated_path = UNIFIED_RESULT_DIR if os.path.isdir(UNIFIED_RESULT_DIR) else None
    if updated_path:
        print(f'Using unified result dir: {updated_path}')
    else:
        print(f'Unified result dir not found: {UNIFIED_RESULT_DIR}')

    for plot_part in ['x','y','z','loss','acc','lr_x','lr_y','primalF']:
        G = {}
        if updated_path:
            for nn in [2, 5, 1]:
                fp_check = updated_path + f'/SGDA_B_updated_N_{nn}_GDA'
                if os.path.exists(fp_check):
                    G[f'GS-GDA-B,N={nn}'] = fp_check
        #G['LS-GS-GDA'] = data_path +'/LS-GS-GDA'
        #G['LS-GS-GDA-S'] = data_path + '/LS-GS-GDA-S'
        #G['LS-GS-GDA-R'] = data_path +'/LS-GS-GDA-R'
        # G['LS-GS-GDA-S-R'] = data_path + '/LS-GS-GDA-S-R'
        G['J-GDA'] = data_path_baseline_ms + '/GDA'
        G['GS-GDA'] = data_path_baseline_ms + '/AGDA'
        G['TiAda'] = data_path_baseline_ms + '/TiAda'
        G['VRLM'] = data_path_baseline_ms + '/VRLM'


        plt.figure(dpi=150)
        plt.figure(figsize=(10, 5))
        fig, ax = plt.subplots()
        is_log = False
        C = 0.0  # value center for log s

        data_xLimit = DATA_LIMIT
        plot_xLimit = PLOT_LIMIT
        for alg_name, file_name in G.items():
            if not os.path.exists(file_name):
                print(f'  Skipping {alg_name}: {file_name} not found')
                continue

            data_xLimit = DATA_LIMIT
            plot_xLimit = PLOT_LIMIT
            with open(file_name, "rb") as fp:  # Unpickling
                record = pickle.load(fp)
                # load x-axis data
                idx = most_frequent_id(record['contraction_times'])
                if 'GS-GDA-B,N=' in alg_name:
                    oracle_complexity_counter = record['oracle_complexity_counter'][idx]
                    sample_complexity_counter = record['sample_complexity_counter'][idx]
                    iter_counter = record['iter_counter'][idx]
                    epoch_counter = record['epoch_counter'][idx]
                    total_oracle_complexity_counter = record['total_oracle_complexity_counter'][idx]
                    total_sample_complexity_counter = record['total_sample_complexity_counter'][idx]
                    total_iter_counter = record['total_iter_counter'][idx]
                    total_epoch_counter = record['total_epoch_counter'][idx]
                    valid_line_search = [i for i in range(len(record['acc'])) if record['contraction_times'][i] == record['contraction_times'][idx]]
                    valid_line_search = valid_line_search[:10]
                    print(record['contraction_times'])
                else:
                    oracle_complexity_counter = _shortest_nonempty(record['oracle_complexity_counter'])
                    sample_complexity_counter = _shortest_nonempty(record['sample_complexity_counter'])
                    iter_counter = _shortest_nonempty(record['iter_counter'])
                    epoch_counter = _shortest_nonempty(record['epoch_counter'])
                    total_oracle_complexity_counter = _shortest_nonempty(record['total_oracle_complexity_counter'])
                    total_sample_complexity_counter = _shortest_nonempty(record['total_sample_complexity_counter'])
                    total_iter_counter = _shortest_nonempty(record['total_iter_counter'])
                    total_epoch_counter = _shortest_nonempty(record['total_epoch_counter'])
                    valid_line_search = [i for i in range(len(record['acc']))]
                if total_iter_counter is None:
                    print(f'  Skipping {alg_name}: all trajectories empty')
                    continue
                valid_line_search = [i for i in valid_line_search if len(record['acc'][i]) > 0]
                if not valid_line_search:
                    print(f'  Skipping {alg_name}: no non-empty trajectories after filter')
                    continue
                if 'GS-GDA-B,N=' not in alg_name:
                    kept_counters = [record['total_iter_counter'][i] for i in valid_line_search]
                    total_iter_counter = _shortest_nonempty(kept_counters)
                    if total_iter_counter is None:
                        print(f'  Skipping {alg_name}: no iter counter among kept trajectories')
                        continue
                #counter = total_oracle_complexity_counter[:data_xLimit]
                counter = total_iter_counter[:data_xLimit]
                data_xLimit = min(data_xLimit, len(counter))
                # load y-axis data
                print(valid_line_search)

                acc = record['acc']
                acc = [acc[i][:data_xLimit] for i in valid_line_search]
                loss = [record['loss'][i][:data_xLimit] for i in valid_line_search]
                primal = [record['primalF'][i][:data_xLimit] for i in valid_line_search]
                error = [[1 - ele[i] for i in range(len(acc[0]))] for ele in acc]
                lr_x = record['lr_x']
                lr_y = record['lr_y']
                lr_x = [lr_x[i][:data_xLimit] for i in valid_line_search]
                lr_y = [lr_y[i][:data_xLimit] for i in valid_line_search]
                norm_sqaure_sto_grad_x = [record['norm_square_sto_grad_x'][i][:data_xLimit] for i in valid_line_search]
                norm_sqaure_sto_grad_y = [record['norm_square_sto_grad_y'][i][:data_xLimit] for i in valid_line_search]
                norm_sqaure_sto_grad_z = [[norm_sqaure_sto_grad_x[i][j] + norm_sqaure_sto_grad_y[i][j] for j in
                                           range(len(norm_sqaure_sto_grad_x[i]))] for i in
                                          range(len(norm_sqaure_sto_grad_x))]


                norm_sqaure_full_grad_x = [record['norm_square_full_grad_x'][i][:data_xLimit] for i in valid_line_search]
                norm_sqaure_full_grad_y = [record['norm_square_full_grad_x'][i][:data_xLimit] for i in valid_line_search]
                norm_sqaure_full_grad_z = [[norm_sqaure_full_grad_x[i][j] + norm_sqaure_full_grad_y[i][j] for j in
                                            range(len(norm_sqaure_full_grad_x[i]))] for i in
                                           range(len(norm_sqaure_full_grad_x))]

                if alg_name == 'VRLM':
                    primalf_mask = _primalf_outlier_mask(primal)
                    loss = _mask_points_by_primalf(loss, primalf_mask, alg_name, 'loss')
                    primal = _mask_points_by_primalf(primal, primalf_mask, alg_name, 'primalF')
                    norm_sqaure_full_grad_x = _mask_points_by_primalf(norm_sqaure_full_grad_x, primalf_mask, alg_name, 'x')
                    norm_sqaure_full_grad_y = _mask_points_by_primalf(norm_sqaure_full_grad_y, primalf_mask, alg_name, 'y')
                    norm_sqaure_full_grad_z = _mask_points_by_primalf(norm_sqaure_full_grad_z, primalf_mask, alg_name, 'z')
                    norm_sqaure_sto_grad_x = _mask_points_by_primalf(norm_sqaure_sto_grad_x, primalf_mask, alg_name, 'x')
                    norm_sqaure_sto_grad_y = _mask_points_by_primalf(norm_sqaure_sto_grad_y, primalf_mask, alg_name, 'y')
                    norm_sqaure_sto_grad_z = _mask_points_by_primalf(norm_sqaure_sto_grad_z, primalf_mask, alg_name, 'z')

                # norm_sqaure_sto_grad_x = normlize_data(norm_sqaure_sto_grad_x)
                # norm_sqaure_sto_grad_y = normlize_data(norm_sqaure_sto_grad_y)
                # norm_sqaure_sto_grad_z = normlize_data(norm_sqaure_sto_grad_z)
                # norm_sqaure_full_grad_x = normlize_data(norm_sqaure_full_grad_x)
                # norm_sqaure_full_grad_y = normlize_data(norm_sqaure_full_grad_y)
                # norm_sqaure_full_grad_z = normlize_data(norm_sqaure_full_grad_z)

                if plot_part == 'x':
                    shadowplot(counter, norm_sqaure_full_grad_x, label_input=alg_name, alpha=0.5, center=C, is_log=is_log,
                               is_var=False, alg_name=alg_name, plot_part='x')
                elif plot_part == 'y':
                    shadowplot(counter, norm_sqaure_full_grad_y, label_input=alg_name, alpha=0.5, center=C, is_log=is_log,
                               is_var=False, alg_name=alg_name, plot_part='y')
                elif plot_part == 'z':
                    shadowplot(counter, norm_sqaure_full_grad_z, label_input=alg_name, alpha=0.5, center=C, is_log=is_log,
                               is_var=False, alg_name=alg_name,plot_part='z')
                elif plot_part == 'acc':
                    #error = [smooth_data(ele,100) for ele in error]
                    shadowplot(counter, error, label_input=alg_name, alpha=0.5, center=C, is_log=is_log, is_var=False,
                               alg_name=alg_name, plot_part='acc')
                elif plot_part == 'loss':
                    shadowplot(counter, loss, label_input=alg_name, alpha=0.5, center=C, is_log=is_log, is_var=False,
                               alg_name=alg_name, plot_part='loss')
                elif plot_part == 'primalF':
                    shadowplot(counter, primal, label_input=alg_name, alpha=0.5, center=C, is_log=is_log, is_var=True,
                               alg_name=alg_name, plot_part='primalF')
                elif plot_part == 'lr_x':
                    shadowplot(counter, lr_x, label_input=alg_name, alpha=0.5, center=C, is_log=is_log, is_var=False,
                               alg_name=alg_name)
                elif plot_part == 'lr_y':
                    shadowplot(counter, lr_y, label_input=alg_name, alpha=0.5, center=C, is_log=is_log, is_var=False,
                               alg_name=alg_name)

        if plot_part == 'x':
            plt.legend(fontsize=15, loc='upper right')
        elif plot_part == 'y':
            plt.legend(fontsize=15, loc='upper right')
        elif plot_part == 'z':
            if mu_y == 0.0001:
                plt.legend(fontsize=15, loc='lower left')
            else:
                plt.legend(fontsize=15, loc='upper right')
        elif plot_part == 'acc':
            plt.legend(fontsize=15, loc='upper right')
        elif plot_part == 'loss' or plot_part == 'primalF':
            plt.legend(fontsize=15, loc='upper right')
        elif plot_part == 'lr_x':
            plt.legend(fontsize=15, loc='lower right')
        elif plot_part == 'lr_y':
            plt.legend(fontsize=15, loc='lower right')

        # plt.legend(fontsize = 15, loc='lower left')
        # plt.legend(fontsize = 15,loc='upper left', bbox_to_anchor=(1.05, 1))
        #plt.xlabel("Number of Oracle Calls", fontsize=15)
        plt.xlabel("Number of epochs", fontsize=15)

        if plot_part == 'x':
            plt.ylabel(r"$\frac{||\nabla_x\mathcal{L}(x_k,y_k)||^2}{||\nabla_x\mathcal{L}(x_0,y_0)||^2}$", fontsize=15)
        elif plot_part == 'y':
            plt.ylabel(r"$\frac{||\nabla_y\mathcal{L}(x_k,y_k)||^2}{||\nabla_y\mathcal{L}(x_0,y_0)||^2}$", fontsize=15)
        elif plot_part == 'z':
            plt.ylabel(r"$\|\nabla\mathcal{L}(x_k,y_k)||^2$", fontsize=15)
            plt.ylabel(r"$\|G(x,y)||^2$", fontsize=15)
            #plt.ylabel(r"$\frac{||\nabla\mathcal{L}(x_k,y_k)||^2}{||\nabla\mathcal{L}(x_0,y_0)||^2}$", fontsize=15)
        elif plot_part == 'acc':
            plt.ylabel(r"Train Error", fontsize=15)
        elif plot_part == 'loss' or plot_part == 'primalF':
            plt.ylabel(r"Loss", fontsize=15)
        elif plot_part == 'lr_x':
            plt.ylabel(r"Stepsize $\tau$", fontsize=15)
        elif plot_part == 'lr_y':
            plt.ylabel(r"Stepsize $\sigma$", fontsize=15)

        # set label size here
        plt.rc('xtick', labelsize=15)
        plt.rc('ytick', labelsize=15)

        # set x,y range here
        #
        # plt.ylim(1e-2,)
        plt.xlim(0,plot_xLimit)


        # set personalized axis scale here
        if plot_part == 'x':
            plt.yscale('log')
        elif plot_part == 'y':
            plt.yscale('log')
        elif plot_part == 'z':
            plt.yscale('log')
            #plt.ylim(0.3, 1.5)
        elif plot_part == 'acc':
            #plt.ylim(0.04, 0.1)
            #plt.xlim(1,160)
            #plt.yscale('log')
            from matplotlib.ticker import ScalarFormatter

            ax.yaxis.set_major_formatter(ScalarFormatter())
        elif plot_part == 'loss' or plot_part == 'primalF':
            #plt.ylim(0.15, 1)
            plt.yscale('log')
        elif plot_part == 'lr_x':
            plt.yscale('log')
        elif plot_part == 'lr_y':
            plt.yscale('log')

        # plt.xscale('log')
        if is_log:
            ax.set_yticklabels([round(np.exp(y) + C, 2) for y in ax.get_yticks()], fontsize=10)
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
        ax.xaxis.offsetText.set_visible(True)
        plt.grid()
        # set title here
        # plt.title('Qudradic_Bilinear_Obj',fontsize = 15)

        data_name_tmp = list(data_name)
        for i in range(len(data_name_tmp)):
            if data_name_tmp[i] == '.':
                data_name_tmp[i] = '_'

        current_date = datetime.now().strftime("%Y%m%d")
        os.makedirs('./figure', exist_ok=True)
        plt.savefig(f'./figure/updated_DRO{"".join(data_name_tmp)}_{plot_part}_{current_date}.pdf', bbox_inches='tight', facecolor='w', dpi=150)
        plt.close()
