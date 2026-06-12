import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from . import dir_helper_functions
from . import math_helper_functions

def plot_matrix_elements(len_t, num_observables, matrix, matrix_name, plot_file_name):
    num_rows = num_observables
    num_cols = num_observables

    t = np.linspace(1, len_t, len_t)

    _, axs = plt.subplots(num_rows,num_cols)
    for m in range(0,num_rows):
        for n in range(0,num_cols):
            axs[m,n].plot(t, matrix[m,n,1:len_t+1])
            axs[m,n].set_title(fr'${matrix_name}_{{{m},{n}}}(t)$')

    dir_helper_functions.make_dir_if_not_exist(plot_file_name)
    plt.savefig(plot_file_name)
    plt.close()

def plot_comparison(nmz_model_params, t, g_pred, g_actual, plot_file_name):
    start = nmz_model_params.num_given_data-1
    matplotlib.rcParams['text.usetex'] = True
    matplotlib.rcParams.update({'text.latex.preamble': r'\usepackage{amsfonts}\usepackage{amsmath}\usepackage{amssymb}\usepackage{textcomp}\usepackage{braket}'})
    fig, axs = plt.subplots(nmz_model_params.num_observables-1, sharex=True, sharey=True, figsize=(20,5))
    for j in range(1, nmz_model_params.num_observables):
        axs[j-1].scatter(nmz_model_params.time_unit_conversion*t[0:np.shape(g_actual)[0]], g_actual[:,j], c=f'{nmz_model_params.observables_colors[j]}', label=nmz_model_params.observables_names[j], alpha=0.3)
        axs[j-1].plot(nmz_model_params.time_unit_conversion*t[start:np.shape(g_pred)[0]], g_pred[start:,j], color="red", linestyle="solid", fillstyle='none')
    
    fig.supxlabel(fr'Time ({nmz_model_params.time_unit})', fontsize=nmz_model_params.fontsize)

    axs.flat[0].set_ylabel("$\\braket{{X}}$", fontsize=nmz_model_params.fontsize)
    axs.flat[1].set_ylabel("$\\braket{{Y}}$", fontsize=nmz_model_params.fontsize)
    axs.flat[2].set_ylabel("$\\braket{{Z}}$", fontsize=nmz_model_params.fontsize)

    for ax in axs.flat:
        ax.tick_params(axis='x', labelsize=nmz_model_params.labelsize)
        ax.tick_params(axis='y', labelsize=nmz_model_params.labelsize)
    
    plt.tight_layout()
    
    dir_helper_functions.make_dir_if_not_exist(plot_file_name)
    plt.savefig(plot_file_name)
    plt.close()

def plot_rms(nmz_model_params, error_array, ts, test_state_filename, plot_file_name):
    memory_kernel_lengths = np.array([*range(0,nmz_model_params.max_memory_kernel_length+1,1)])
    plt.plot(memory_kernel_lengths*nmz_model_params.snapshot_sample_rate*nmz_model_params.dt, error_array, 'm--')
    plt.title(f"Initial Test State {ts}:  {test_state_filename}")
    plt.xlabel(fr"Memory Kernel Length ({nmz_model_params.time_unit})", fontsize=nmz_model_params.fontsize)
    plt.ylabel('RMSE', fontsize=nmz_model_params.fontsize)

    dir_helper_functions.make_dir_if_not_exist(plot_file_name)
    plt.savefig(plot_file_name)
    plt.close()

def plot_rms_and_norm(nmz_model_params, memory_kernel_lengths, avg_omega_norms, error_array, plot_file_name):
    h_values = np.array(memory_kernel_lengths)
    avg_norm_array = avg_omega_norms
    _, ax1 = plt.subplots(figsize=(nmz_model_params.figsize_width, nmz_model_params.figsize_height))

    matplotlib.rcParams['text.usetex'] = True
    matplotlib.rcParams.update({'text.latex.preamble': r'\usepackage{amsfonts}\usepackage{amsmath}\usepackage{amssymb}\usepackage{textcomp}\usepackage{braket}\usepackage{bm}'})

    avg_error_array = math_helper_functions.calculate_all_avg_errors(error_array, len(h_values), np.shape(error_array)[0])
    x_axis_data = h_values*nmz_model_params.snapshot_sample_rate*nmz_model_params.dt
    y_axis_data = avg_error_array

    ax1.plot(x_axis_data, avg_error_array, 'm--', label='$\\overline{\\text{RMSE}}$')

    if nmz_model_params.plot_rmse_uncertainty:
        error_bounds = math_helper_functions.calculate_bounds(error_array, len(h_values))
        ax1.fill_between(h_values*nmz_model_params.snapshot_sample_rate*nmz_model_params.dt, avg_error_array - error_bounds, avg_error_array + error_bounds, color='m', alpha=0.1, label="$1\\sigma$ Error on RMSE")

    if nmz_model_params.plot_rmse_fit:
        try:
            (params, _) = curve_fit(math_helper_functions.exponential_decay,  x_axis_data,  y_axis_data,  p0=(1, -0.5, 0))
            print(f"The RMSE exponential decay function fit is y = {params[0]}e^({params[1]}x)+{params[2]}")
            ax1.plot(x_axis_data, math_helper_functions.exponential_decay(x_axis_data, params[0], params[1], params[2]), color='orange', linestyle="solid", label='Fit to $\\overline{\\text{RMSE}}$')
        except RuntimeError:
            print("The RMSE cannot be fit to an exponential decay function.")

    ax1.set_xlabel(fr"Memory Kernel Length (h) ({nmz_model_params.time_unit})", fontsize=nmz_model_params.fontsize)
    ax1.set_ylabel('$\\overline{\\text{RMSE}}$', fontsize=nmz_model_params.fontsize, color='m')
    ax1.tick_params(axis='x', labelsize=nmz_model_params.labelsize)
    ax1.tick_params(axis='y', labelsize=nmz_model_params.labelsize, colors='m')

    ax2 = ax1.twinx()

    start_index = min(1, nmz_model_params.plot_only_memory_kernel)
    ax2.scatter(x_axis_data[start_index:], avg_norm_array[start_index:], c='c', label='NMZ Operators Norm (average)')
    ax2.set_ylabel("NMZ Operators Norm ($\\overline{||\\hat{\\bm{\\Omega}}^{(l)}_{\\Delta}||}$)", fontsize=nmz_model_params.fontsize, color='c')

    if nmz_model_params.plot_op_norm_fit:
        try:
            (params_n, _) = curve_fit(math_helper_functions.exponential_decay, x_axis_data, avg_norm_array, p0=(1,-0.5,0))
            print(f"The NMZ Operators Norm exponential decay function fit is y = {params_n[0]}e^({params_n[1]}x)+{params_n[2]}")
            ax2.plot(x_axis_data, math_helper_functions.exponential_decay(x_axis_data, params_n[0], params_n[1], params_n[2]), 'b', label="Fit to NMZ Operators Norm")
        except RuntimeError:
            print("The NMZ Operators Norm cannot be fit to an exponential decay function.")

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc=9)
    ax2.tick_params(axis='x', labelsize=nmz_model_params.labelsize)
    ax2.tick_params(axis='y', labelsize=nmz_model_params.labelsize, colors='c')
    ax2.yaxis.get_offset_text().set_fontsize(nmz_model_params.fontsize)

    plt.tight_layout()

    dir_helper_functions.make_dir_if_not_exist(plot_file_name)
    plt.savefig(plot_file_name)
    plt.show()
    plt.close()