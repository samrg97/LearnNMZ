from sklearn.metrics import root_mean_squared_error
import sys
import numpy as np

def compute_rms_error(g_actual, g_pred, num_observables):
    rms_array = np.empty((num_observables,))
    for j in range(1, num_observables):
        rms_array[j] = root_mean_squared_error(g_actual[:,j], g_pred[:,j])

        if np.isposinf(rms_array[j]):
            print(g_pred[:,j])
            sys.exit()

    rms_squared = 0
    for j in range(1, num_observables):
        rms_squared += rms_array[j]**2
    rms = np.sqrt(rms_squared)

    return rms

def calculate_avg(data):
    return np.mean(data)

def calculate_bounds(data_array, num_mem_kernel_lengths):
    bounds = np.empty((num_mem_kernel_lengths,))
    for h_index in range(0, num_mem_kernel_lengths):
        values_at_specific_h = data_array[:,h_index]
        std_value = np.std(values_at_specific_h)
        bounds[h_index] = std_value
    
    return bounds

def calculate_all_avg_errors(error_array, num_mem_kernel_lengths, num_test_states):
    sum_error = np.zeros((num_mem_kernel_lengths,))
    for h in range(0, len(sum_error)):
        for s in range(0, num_test_states):
            sum_error[h] += error_array[s][h] / num_test_states
    
    return sum_error

def calculate_operator_norms(omega):
    omega_norms = np.empty((len(omega),))
    for i in range(0, len(omega_norms)):
        omega_norms[i] = np.linalg.norm(omega[i])
    
    return omega_norms

def calculate_avg_norms(all_omega_norms):
    (num_models, kernel_length) = np.shape(all_omega_norms)
    avg_omega_norms = np.empty((kernel_length,))

    for i in range(0, kernel_length):
        avg_omega_norms[i] = sum(all_omega_norms[:,i]) / num_models

    return avg_omega_norms

def exponential_decay(t, a, b, c):
    return a*np.exp(b*t)+c