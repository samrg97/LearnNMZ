import numpy as np
import pandas as pd

from . import dir_helper_functions
from . import math_helper_functions
from . import plotter_functions

def predict_data(nmz_model_params, g_actual, g_emu, omega, memory_kernel_length_cutoff):
    g_pred = np.empty_like(g_actual)
    total_time = np.shape(g_pred)[0]

    if nmz_model_params.use_emulated_test_data:
        g_pred[0:nmz_model_params.num_given_data] = g_emu[0:nmz_model_params.num_given_data]
    else:
        g_pred[0:nmz_model_params.num_given_data] = g_actual[0:nmz_model_params.num_given_data]

    for k in range(nmz_model_params.num_given_data-1,total_time-1):
        omega_sum = np.zeros((1,nmz_model_params.num_observables))
        for l in range(0, min(k, memory_kernel_length_cutoff)+1):
            if k-l < 0:
                print('ERROR:  Invalid term in operator summation')
            omega_sum += np.dot(omega[l], g_pred[k-l])
        g_pred[k+1] = omega_sum
    
    return g_pred

def save_predicted_data(g_pred, parent_folder, num_observables, t):
    data_dict = {'time': t}
    initial_state_name = f'{g_pred[0,0]:.4f}'
    for j in range(0, num_observables):
        if j < num_observables-1:
            initial_state_name += f'_{g_pred[0,j+1]:.4f}'
        data_dict[f'g{j}'] = g_pred[:,j]

    df = pd.DataFrame(data_dict)
    data_filename = f'{parent_folder}/predicted_data/raw_data/delta_{(t[1]-t[0]):.2f}/initial_state_{initial_state_name}.csv'
    dir_helper_functions.make_dir_if_not_exist(data_filename)
    df.to_csv(data_filename)

def predict_and_compare(nmz_model_params, omega, memory_kernel_length_cutoff, t, g_actual, g_emu, plot_file_name):
    g_pred = predict_data(nmz_model_params, g_actual, g_emu, omega, memory_kernel_length_cutoff)
    save_predicted_data(g_pred, nmz_model_params.parent_folder, nmz_model_params.num_observables, t)
    rms = math_helper_functions.compute_rms_error(g_actual[nmz_model_params.num_given_data-1:], g_pred[nmz_model_params.num_given_data-1:], nmz_model_params.num_observables)
    plotter_functions.plot_comparison(nmz_model_params, t, g_pred, g_actual, plot_file_name)
    return rms

def generate_comparisons(nmz_model_params, t, g_actual, g_emu, omega, error_array, ts):
    compare_plots_folder = f"{nmz_model_params.parent_folder}/plots/comparisons/delta_{nmz_model_params.snapshot_sample_rate}/"
    test_error_file_name = f"{compare_plots_folder}/test_state_{ts}_rms_errors.txt"

    dir_helper_functions.make_dir_if_not_exist(compare_plots_folder)
    with open(test_error_file_name, "w") as error_file:
        for h in range(0, nmz_model_params.max_memory_kernel_length+1):
            compare_plot_file_name = f"{compare_plots_folder}/plot_comparison_test_state_{ts}_h_{h}.png"

            rms = predict_and_compare(nmz_model_params, omega, h, t, g_actual, g_emu, compare_plot_file_name)
            error_file.write(f"Test State {ts}, H = {h} ---> RMSE = {rms}\n")
            error_array[h] = rms
        
        error_file.close()
        return error_array