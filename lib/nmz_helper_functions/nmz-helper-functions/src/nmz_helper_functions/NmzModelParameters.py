import sys
   

class NmzModelParameters:
    def __init__(self, config):
        self.emulated_data_folder = 0
        self.use_emulated_test_data = 0
        self.figsize_width = 6.4
        self.figsize_height = 4.8
        self.fontsize = 20
        self.labelsize = 20

        self.debug = config["debug"]

        self.data_length = config["data_properties"]["data_length"]
        self.dt = config["data_properties"]["dt"]
        self.num_timeseries = config["data_properties"]["num_timeseries"]
        self.time_unit = config["data_properties"]["time_unit"]
        if self.time_unit == "us":
            self.time_unit = fr"$\mu$s"
        self.time_unit_conversion = config["data_properties"]["time_unit_conversion"]

        self.num_observables = config["data_properties"]["observables_parameters"]["number_of_observables"]
        self.observables_names = config["data_properties"]["observables_parameters"]["observables_names"]
        self.observables_colors = config["data_properties"]["observables_parameters"]["observables_colors"]

        self.parent_folder = config["folders"]["parent_folder"]
        self.data_folder = config["folders"]["data_folder"]
        self.dataset_name = self.data_folder.split('/')[2]
        if "emulated_data_folder" in config["folders"]:
            self.emulated_data_folder = config["folders"]["emulated_data_folder"]

        self.num_training_timeseries = config["model_parameters"]["num_training_timeseries"]
        self.num_given_data = config["model_parameters"]["num_given_data"]
        self.snapshot_sample_rate = config["model_parameters"]["snapshot_sample_rate"]
        self.num_given_data = max(1, int(self.num_given_data / self.snapshot_sample_rate))
        self.num_snapshots = int(self.data_length / self.snapshot_sample_rate)
        self.max_memory_kernel_length = config["model_parameters"]["max_memory_kernel_length"]
        self.test_timeseries_horizon = config["model_parameters"]["test_timeseries_horizon"]
        self.test_timeseries_horizon = int(self.test_timeseries_horizon / self.snapshot_sample_rate)
        if "use_emulated_test_data" in config["model_parameters"]:
            self.use_emulated_test_data = config["model_parameters"]["use_emulated_test_data"]

        if "figsize_width" in config["plot_hyperparameters"]:
            self.figsize_width = config["plot_hyperparameters"]["figsize_width"]
        if "figsize_height" in config["plot_hyperparameters"]:
            self.figsize_height = config["plot_hyperparameters"]["figsize_height"]
        if "fontsize" in config["plot_hyperparameters"]:
            self.fontsize = config["plot_hyperparameters"]["fontsize"]
        if "labelsize" in config["plot_hyperparameters"]:
            self.labelsize = config["plot_hyperparameters"]["labelsize"]
        self.plot_rmse_fit = config["plot_hyperparameters"]["plot_rmse_fit"]
        self.plot_rmse_uncertainty = config["plot_hyperparameters"]["plot_rmse_uncertainty"]
        self.plot_op_norm_fit = config["plot_hyperparameters"]["plot_op_norm_fit"]
        self.plot_only_memory_kernel = config["plot_hyperparameters"]["plot_only_memory_kernel"]
    
    def __str__(self):
        properties_str = f"Results from run will be saved to {self.parent_folder}\n"

        properties_str += "Data Properties:\n"
        properties_str += f"\tDataset Location:\t{self.data_folder}\n"
        properties_str += f"\tTotal number of timesteps per time series:\t{self.data_length}\n"
        properties_str += f"\tAmount of time inbetween each timestep:\t{self.dt} ({self.time_unit})\n"
        properties_str += f"\tTotal number of time series in the dataset:\t{self.num_timeseries}\n"
        properties_str += f"\tTotal number of observables:\t{self.num_observables}\n"

        properties_str += "Model Properties:\n"
        properties_str += f"\tTotal number of initial history timesteps used for model predictions:\t{self.num_given_data}\n"
        properties_str += f"\tDownsampling rate of data, in timesteps:\t{self.snapshot_sample_rate}\n"
        properties_str += f"\tMaximum computed memory kernel length:\t{self.max_memory_kernel_length}\n"

        return properties_str
    
    def check_parameters(self):
        if self.debug != 0 and self.debug != 1:
            print("ERROR:  \"debug\" is a boolean (must be either 0 or 1)")
            sys.exit(1)
        if self.data_length <= 0 or self.data_length != int(self.data_length):
            print("ERROR:  \"data_length\" must be a positive integer")
            sys.exit(1)
        if self.dt <= 0:
            print("ERROR:  \"dt\" must be positive")
            sys.exit(1)
        if self.num_timeseries < 1 or self.num_timeseries != int(self.num_timeseries):
            print("ERROR:  \"num_timeseries\" must be a positive integer")
            sys.exit(1)
        if self.time_unit_conversion <= 0:
            print("ERROR:  \"time_unit_conversion\" must be positive")
            sys.exit(1)
        if self.num_observables < 1 or self.num_observables != int(self.num_observables):
            print("ERROR:  \"num_observables\" must be a positive integer")
            sys.exit(1)
        if self.num_training_timeseries < 1 or self.num_training_timeseries != int(self.num_training_timeseries):
            print("ERROR:  \"num_training_timeseries\" must be a positive integer")
            sys.exit(1)
        if self.num_training_timeseries > self.num_timeseries:
            print("ERROR:  The number of training time series cannot exceed the total number of time series")
            sys.exit(1)
        if self.num_given_data < 1:
            print("ERROR:  \"num_given_data\" must be at least 1")
            sys.exit(1)
        if self.num_given_data >= self.num_snapshots:
            print("ERROR:  \"num_given_data\" must not exceed the total data length")
            sys.exit(1)
        if self.max_memory_kernel_length > self.num_snapshots - 2:
            print("ERROR:  The maximum memory kernel length cannot exceed the number of snapshots minus two (h <= N - 2)")
            sys.exit(1)
        if self.test_timeseries_horizon > self.num_snapshots:
            print("ERROR:  \"test_timeseries_horizon\" must not exceed the total data length")
            sys.exit(1)
        if self.use_emulated_test_data != 0 and self.use_emulated_test_data != 1:
            print("ERROR:  \"use_emulated_test_data\" is a boolean (must be either 0 or 1)")
            sys.exit(1)
        if self.figsize_width <= 0:
            print("ERROR:  \"figsize_width\" must be a positive number")
            sys.exit(1)
        if self.figsize_height <= 0:
            print("ERROR:  \"figsize_height\" must be a positive number")
            sys.exit(1)
        if self.plot_rmse_fit != 0 and self.plot_rmse_fit != 1:
            print("ERROR:  \"plot_rmse_fit\" is a boolean (must be either 0 or 1)")
            sys.exit(1)
        if self.plot_rmse_uncertainty != 0 and self.plot_rmse_uncertainty != 1:
            print("ERROR:  \"plot_rmse_uncertainty\" is a boolean (must be either 0 or 1)")
            sys.exit(1)
        if self.plot_op_norm_fit != 0 and self.plot_op_norm_fit != 1:
            print("ERROR:  \"plot_op_norm_fit\" is a boolean (must be either 0 or 1)")
            sys.exit(1)
        if self.plot_only_memory_kernel != 0 and self.plot_only_memory_kernel != 1:
            print("ERROR:  \"plot_only_memory_kernel\" is a boolean (must be either 0 or 1)")
            sys.exit(1)
        
