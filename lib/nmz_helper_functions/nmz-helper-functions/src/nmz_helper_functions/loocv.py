import numpy as np
import shutil
import os

from . import dir_helper_functions
from . import linear_learning_algo
from . import math_helper_functions
from . import loaders_and_savers
from . import predictions
from . import plotter_functions
from . import NmzModelParameters

def loocv(nmz_model_params):
    memory_kernel_lengths = [*range(0, nmz_model_params.max_memory_kernel_length+1, 1)]

    error_array = np.zeros((nmz_model_params.num_timeseries, nmz_model_params.max_memory_kernel_length+1))
    all_omega_norms = np.zeros((nmz_model_params.num_timeseries, nmz_model_params.max_memory_kernel_length+1))

    # Create temporary folders for separating training and testing data
    train_data_folder = f"{nmz_model_params.parent_folder}/temp_training_folder/"
    test_data_folder = f"{nmz_model_params.parent_folder}/temp_testing_folder/"
    dir_helper_functions.make_dir_if_not_exist(train_data_folder)
    dir_helper_functions.make_dir_if_not_exist(test_data_folder)

    state_filenames = sorted(os.listdir(nmz_model_params.data_folder))
    if nmz_model_params.emulated_data_folder != 0:
        emu_state_filenames = sorted(os.listdir(nmz_model_params.emulated_data_folder))
    else:
        emu_state_filenames = 0

    for ts in range(0, len(state_filenames)):
        test_state = state_filenames[ts]

        # Clear the temporary training and test data folders to prepare data for the next NMZ model
        dir_helper_functions.clear_temp_folder(train_data_folder)
        dir_helper_functions.clear_temp_folder(test_data_folder)

        # Copy the test time series from the data folder to the temprorary test data folder
        test_state_file_src = f"{nmz_model_params.data_folder}/{test_state}"
        test_state_file_dst = f"{test_data_folder}/{test_state}"
        shutil.copyfile(test_state_file_src, test_state_file_dst)

        if emu_state_filenames != 0:
            test_emu_state = f"{nmz_model_params.emulated_data_folder}/{emu_state_filenames[ts]}"
        else:
            test_emu_state = 0

        print(f"Test Initial State {ts}:  {test_state}")
        if test_emu_state != 0:
            print(f"Emulator Test Initial State {ts}: {test_emu_state}")

        # Copy the training time series data from the data folder to the temporary training data folder
        for state in state_filenames:
            if state != test_state:
                state_file_src = f"{nmz_model_params.data_folder}/{state}"
                state_file_dst = f"{train_data_folder}/{state}"
                shutil.copyfile(state_file_src, state_file_dst)

        # TRAINING - learn operators from training data
        print("\tLearning NMZ operators from training data...", end="")
        omega = linear_learning_algo.learn_linear_NMZ_model(nmz_model_params, train_data_folder, ts)
        W = np.zeros((1,))
        print("Done")

        all_omega_norms[ts] = math_helper_functions.calculate_operator_norms(omega)

        # TESTING - test the learned NMZ model on the left-out state
        print("\tGenerating model prediction plots...", end="")
        rms_ts_filename = f'{nmz_model_params.parent_folder}/plots/rms_error/delta_{nmz_model_params.snapshot_sample_rate}/plot_error_test_state_{ts}.png'
        if os.path.isfile(test_state_file_dst):
            (t, g_actual) = loaders_and_savers.load_data(nmz_model_params, test_state_file_dst, "test")
            if test_emu_state:
                (_, g_emu) = loaders_and_savers.load_data(nmz_model_params, test_emu_state, "test")
            else:
                g_emu = [] 
            error_array[ts] = predictions.generate_comparisons(nmz_model_params, t, g_actual, g_emu, omega, error_array[ts], ts)
        else:
            print(f'\nERROR: test data file not found: {test_state_file_dst}')
        
        print("Done")

        print("\tGenerating RMSE plot...", end="")
        if test_emu_state:
            plotter_functions.plot_rms(nmz_model_params, error_array[ts], ts, test_emu_state, rms_ts_filename)
        else:
            plotter_functions.plot_rms(nmz_model_params, error_array[ts], ts, test_state_file_dst, rms_ts_filename)
        print("Done")
        
        ts += 1
    
    print("Completing final calculations of average RMSE and operator norms...", end="")
    sum_error = np.zeros((len(memory_kernel_lengths),))
    for h in range(0, len(sum_error)):
        for s in range(0, ts):
            sum_error[h] += error_array[s][h] / ts

    avg_omega_norms = math_helper_functions.calculate_avg_norms(all_omega_norms)
    print("Done")

    print("Displaying average RMSE plot. Close plot window to end program.")
    rms_file_name = f'{nmz_model_params.parent_folder}/plots/rms_error/delta_{nmz_model_params.snapshot_sample_rate}/plot_average_error_and_norms_with_fits.png'
    plotter_functions.plot_rms_and_norm(nmz_model_params, np.array(memory_kernel_lengths), avg_omega_norms, error_array, rms_file_name)