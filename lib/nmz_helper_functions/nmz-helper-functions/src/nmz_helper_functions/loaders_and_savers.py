import pandas as pd
import csv
import numpy as np
import os
import json
import sys

from . import dir_helper_functions
from . import NmzModelParameters

def load_config(config_filename):
    config_file = open(config_filename)
    config = json.load(config_file)
    nmz_model_params = NmzModelParameters.NmzModelParameters(config)
    return nmz_model_params

def load_data(nmz_model_params, data_filename, mode):
    uninitialized_value = -9999.999
    df = pd.read_csv(data_filename)
    
    t_raw = np.array(df['time'].tolist(),dtype=float)

    g_raw = np.full((len(t_raw),nmz_model_params.num_observables), uninitialized_value)
    for j in range(0, nmz_model_params.num_observables):
        g_raw[:,j] = np.array(df[f'g{j}'].tolist(),dtype=float)
    
    if mode == "train":
        time_length = nmz_model_params.num_snapshots
    elif mode == "test":
        time_length = nmz_model_params.test_timeseries_horizon
    else:
        print("ERROR:  Unknown data loading mode")
        sys.exit(1)

    t_final = np.full((time_length,), uninitialized_value)
    g_final = np.full((time_length,nmz_model_params.num_observables), uninitialized_value)
    k = 0
    t = 0
    while k < time_length and t < nmz_model_params.data_length:
        t_final[k] = t_raw[t]
        g_final[k] = g_raw[t,:]

        k += 1
        t += nmz_model_params.snapshot_sample_rate

    comparison_array = (t_final == uninitialized_value)
    if comparison_array.any():
        print("ERROR:  Time array not correctly initialized")
    
    comparison_array = (g_final == uninitialized_value)
    if comparison_array.any():
        print("ERROR:  Data array not correctly initialized")

    return (t_final, g_final)

def load_discrete_operators(nmz_model_params):
    fil_name = f'{nmz_model_params.parent_folder}/operators/omega/delta_factor_{nmz_model_params.snapshot_sample_rate}_dataset_{nmz_model_params.dataset_name}_omega_operators.csv'

    with open(fil_name, 'r') as f:
        reader = csv.reader(f)
        omega_raw = list(reader)
    
    omega_length = nmz_model_params.max_memory_kernel_length + 1
    omega = np.empty((omega_length,nmz_model_params.num_observables,nmz_model_params.num_observables), dtype='float64')
    k = 0
    i = 0
    for row in omega_raw:
        if k >= omega_length:
            break

        omega[k,i] = row
        i += 1
        if (i % nmz_model_params.num_observables) == 0:
            i = 0
            k += 1

    W = np.genfromtxt(f'{nmz_model_params.parent_folder}/operators/W/delta_factor_{nmz_model_params.snapshot_sample_rate}_dataset_{nmz_model_params.dataset_name}_W_operators.csv', delimiter=',')

    return (omega, W)

def save_operators(C, omega, W, C_file_name, omega_file_name, W_file_name):
    # Save the correlation matrix
    dir_helper_functions.make_dir_if_not_exist(C_file_name)
    with open(C_file_name, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=',')
        for k in range(0,np.shape(C)[2]):
            writer.writerows(C[:,:,k])

    # Save the omega operators
    dir_helper_functions.make_dir_if_not_exist(omega_file_name)
    with open(omega_file_name, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=',')
        for i in range(0,len(omega)):
            writer.writerows(omega[i])

    # Save the orthgonal dynamics (not used)
    dir_helper_functions.make_dir_if_not_exist(W_file_name)
    if W.ndim <= 2:
        np.savetxt(W_file_name, W, delimiter=',')
    else:
        with open(W_file_name, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile, delimiter=',')
            for i in range(0,len(W)):
                writer.writerows(W[i])

def load_data_matrix(nmz_model_params, train_data_folder):
    uninitialized_value = -888.888
    data_matrix = np.full((nmz_model_params.num_observables, nmz_model_params.num_training_timeseries, nmz_model_params.num_snapshots), uninitialized_value)

    i = 0
    data_directory = os.fsencode(train_data_folder)
    for file in os.listdir(data_directory):
        if i >= nmz_model_params.num_training_timeseries:
            print(f'ERROR:  We have exceeded the total amount of training data!')
            break

        data_filename = os.fsdecode(file)
        (t,g_actual) = load_data(nmz_model_params, train_data_folder + data_filename, "train")
        data_matrix[:,i,:] = np.transpose(g_actual)

        i += 1

    comparison_array = (data_matrix == uninitialized_value)
    if comparison_array.any():
        print("ERROR:  Data matrix not correctly initialized")

        indices = np.where(data_matrix == uninitialized_value)
        print(list(zip(*indices)))

    return (t, data_matrix)