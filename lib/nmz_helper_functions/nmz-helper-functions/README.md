# nmz_helper_functions

## Table of Contents

- [Installation](#installation)
- [Configuration Files](#configuration-files)

## Installation

```console
cd <directory containing pyproject.toml for nmz-helper-functions library>
pip install -e .
```

## Configuration Files

In order to train an NMZ model on data, a JSON file is required to handle information needed to process data and set parameters for plotting software.  Descriptions of the keys in the JSON file are listed below and an example JSON file is included in this library (example_config_file.json).

### debug
- Turning Debug Mode on prints more information about what is occuring during the learning process and plot generation. Useful for diagnosing problems.
- Set to 0 to turn Debug Mode off, set to 1 to turn Debug Mode on

### data_properties
#### data_length
- The total number of timesteps in each time series in the dataset
- Must be an integer greater than 0

#### dt
- The amount of time between each time step in units specified by the ```time_unit``` parameter
- Must be greater than 0

#### num_timeseries
- The total number of time series in the dataset
- Must be an integer greater than 0

#### time_unit
- Specifies the desired time unit to be displayed on time axis labels in all generated plots.  Note: this is not necessarily the same unit of time as the time unit actually used in the data.

#### time_unit_conversion
- Specifies the conversion factor to convert the actual time unit used in the data to the time unit specified by ```time_unit```.  For example, if the time unit used in the data is in seconds but ```time_unit``` is milliseconds, then ```time_unit_conversion``` should be set to 1000.
- Must be greater than 0

#### observables_parameters
##### number_of_observables
- Specifies the number of dimensions of the observables vector ```g(t)``` in the NMZ equation
- Must be an integer greater than 0

##### observables_names
- Specifies the names of the observables in the observables vector ```g(t)``` in the NMZ equation. These names are used in the axis labels of the generated plots.

##### observables_colors
- Specifies the color of the datapoints of each observable in the observables vector ```g(t)``` used in the generated plots.
- Must be valid matplotlib color codes

### folders
#### parent_folder
- The relative directory of the folder where all generated plots and models will be stored.  This folder path is relative to the location of the python script or Jupyter notebook that loads in the config JSON file.

#### data_folder
- The relative directory of the folder where the data will be loaded from.  This folder path is relative to the location of the python script or Jupyter notebook that loads in the config JSON file.

#### emulated_data_folder
- The relative directory of the folder where the emulated data will be loaded from.  This folder path is relative to the location of the python script or Jupyter notebook that loads in the config JSON file.
- Optional

### model_parameters
#### num_training_timeseries
- The number of time series in the dataset that will be used to train NMZ models.
- Must not exceed the total number of time series in the dataset

#### num_given_data
- The total number of datapoints at the start of each test time series an NMZ model will use to inform its future predictions. For example, if ```num_given_data = 20```, then model predictions will start with the 21st datapoint and the model will use the first 20 NMZ operators to predict the 21st datapoint.
- Must be a positive integer

#### snapshot_sample_rate
- The downsampling rate of the time series data.  For example, if ```snapshot_sample_rate = 5```, then only data at every 5th timestep will be used to train and test the learned NMZ models.
- Must be a positive integer

#### max_memory_kernel_length
- The NMZ models will learn a memory kernel up to order ```max_memory_kernel_length```.  For example, if ```max_memory_kernel_length = 39```, then the learning algorithm will learn NMZ operators up to and including $\Omega^{(39)}$
- Must be an integer, greater than or equal to 0, and less than or equal to $\frac{data\_length}{snapshot\_sample\_rate} - 2$

#### test_timeseries_horizon
- Specifies the number of timesteps loaded from the test time series data.  Model predictions will not be made beyond this timestep horizon.
- Must be a positive integer and less than or equal to ```data_length```

#### use_emulated_test_data
- Determines whether the initial test time series data used to inform model predictions will come from ```data_folder``` or ```emulated_data_folder```
- Set to 0 to load initial test time series data from ```data_folder```, set to 1 to load initial test time series data from ```emulated_data_folder```

### plot_hyperparameters
#### figsize_width
- Sets the width of the figure of each plot containing $\overline{\text{RMSE}}$ and $\overline{||\hat{\Omega}^{(l)}||}$ as a function of memory kernel length.  See the ```figsize``` argument in ```matplotlib.pyplot.subplots()``` for more information.
- Must be greater than 0

#### figsize_height
- Sets the height of the figure of each plot containing $\overline{\text{RMSE}}$ and $\overline{||\hat{\Omega}^{(l)}||}$ as a function of memory kernel length.  See the ```figsize``` argument in ```matplotlib.pyplot.subplots()``` for more information.
- Must be greater than 0

#### plot_only_memory_kernel
- Determines whether plots of the NMZ operator norms contain $||\hat{\Omega}^{(0)}||$
- Set to 0 to include $||\hat{\Omega}^{(0)}||$ in the NMZ operator norms plots, set to 1 to exclude $||\Omega^{(0)}||$ from the NMZ operator norms plots

#### plot_rmse_fit
- Determines whether plots of $\overline{\text{RMSE}}$ as a function of memory kernel length include an exponential decay fit to it
- Set to 0 to not calculate and display an exponential decay fit to the $\overline{\text{RMSE}}$ function, set to 1 to calculate and display an exponential decay fit to the $\overline{\text{RMSE}}$ function

#### plot_op_norm_fit
- Determines whether plots of $\overline{||\hat{\Omega}^{(l)}||}$ as a function of memory kernel length include an exponential decay fit to it
- Set to 0 to not calculate and display an exponential decay fit to the $\overline{||\hat{\Omega}^{(l)}||}$ function, set to 1 to calculate and display an exponential decay fit to the $\overline{||\hat{\Omega}^{(l)}||}$ function

#### labelsize
- Sets the size of axis tick labels on all generated plots
- Must be a positive integer

#### fontsize
- Sets the size of axis labels and axis offset text on all generated plots
- Must be a positive integer