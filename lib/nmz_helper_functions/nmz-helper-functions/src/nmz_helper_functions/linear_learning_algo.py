import numpy as np
import matplotlib.pyplot as plt

from . import dir_helper_functions
from . import plotter_functions
from . import loaders_and_savers

def create_correlation_matrix(nmz_model_params, data_matrix):
    num_evolutions = np.shape(data_matrix)[1]
    correlation_matrix = np.empty((nmz_model_params.num_observables, nmz_model_params.num_observables, nmz_model_params.num_snapshots))

    for k in range(0, nmz_model_params.num_snapshots):
        pre_factor = 1 / (num_evolutions*(nmz_model_params.num_snapshots-k))
        matrix_sum = np.zeros((nmz_model_params.num_observables,nmz_model_params.num_observables))
        for l in range(0, nmz_model_params.num_snapshots - k):
            matrix_sum += np.matmul(data_matrix[:,:,k+l], np.transpose(data_matrix[:,:,l]))
        
        correlation_matrix[:,:,k] = pre_factor*matrix_sum

    time_length = min(10, nmz_model_params.data_length-1)
    plotter_functions.plot_matrix_elements(time_length, nmz_model_params.num_observables, correlation_matrix, 'C', f'{nmz_model_params.parent_folder}/plots/matrix_elements/C_elements_delta_{nmz_model_params.snapshot_sample_rate}.png')

    return correlation_matrix

def learn_omega0(correlation_matrix):
    C0_inv = np.linalg.inv(correlation_matrix[:,:,0])
    omega_0 = np.matmul(correlation_matrix[:,:,1], C0_inv)

    return (omega_0, C0_inv)

def learn_memory_kernel(nmz_model_params, omega_0, correlation_matrix, C0_inv):
    omega = np.empty((nmz_model_params.max_memory_kernel_length+1,nmz_model_params.num_observables,nmz_model_params.num_observables))
    omega[0] = omega_0

    # Learn the memory kernel
    for n in range(0, nmz_model_params.max_memory_kernel_length):
        sum_term = np.zeros((nmz_model_params.num_observables,nmz_model_params.num_observables))
        for l in range(0, n+1):
            sum_term += np.matmul(omega[l], correlation_matrix[:,:,n-l+1])

        first_term = correlation_matrix[:,:,n+2] - sum_term
        
        omega[n+1] = np.matmul(first_term, C0_inv)
    
    # Save plots of the matrix elements of the omega operators
    num_rows = nmz_model_params.num_observables
    num_cols = nmz_model_params.num_observables

    t = np.linspace(0, nmz_model_params.max_memory_kernel_length+1, nmz_model_params.max_memory_kernel_length+1)

    fig, axs = plt.subplots(num_rows,num_cols,figsize=(20,10))
    for m in range(0,num_rows):
        for n in range(0,num_cols):
            axs[m,n].plot(t*nmz_model_params.dt, omega[:,m,n])
            axs[m,n].set_title(fr'$\Omega_{{{m},{n}}}(t)$')
            axs[m,n].set_xlabel(fr'Time ($\mu$s)')

    plt.tight_layout()
    plot_file_name = f'{nmz_model_params.parent_folder}/plots/matrix_elements/omega_elements_delta_{nmz_model_params.snapshot_sample_rate}.png'
    dir_helper_functions.make_dir_if_not_exist(plot_file_name)
    plt.savefig(plot_file_name)
    plt.close()

    return omega

def learn_linear_NMZ_model(nmz_model_params, train_data_folder, ts):
    (t, data_matrix) = loaders_and_savers.load_data_matrix(nmz_model_params, train_data_folder)
    correlation_matrix = create_correlation_matrix(nmz_model_params, data_matrix)
    (omega_0, C0_inv) = learn_omega0(correlation_matrix)

    omega = learn_memory_kernel(nmz_model_params, omega_0, correlation_matrix, C0_inv)

    C_filename = f'{nmz_model_params.parent_folder}/operators/C/delta_factor_{nmz_model_params.snapshot_sample_rate}_test_state_{ts}_C_operators.csv'
    omega_filename = f'{nmz_model_params.parent_folder}/operators/omega/delta_factor_{nmz_model_params.snapshot_sample_rate}_test_state_{ts}_omega_operators.csv'
    W_filename = f'{nmz_model_params.parent_folder}/operators/W/delta_factor_{nmz_model_params.snapshot_sample_rate}_test_state_{ts}_W_operators.csv'

    W = np.zeros((1,))
    loaders_and_savers.save_operators(correlation_matrix, omega, W, C_filename, omega_filename, W_filename)

    return omega