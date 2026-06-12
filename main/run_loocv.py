import sys
import importlib

nmz_helper_functions = importlib.import_module("nmz_helper_functions")
from nmz_helper_functions.dir_helper_functions import *
from nmz_helper_functions.plotter_functions import *
from nmz_helper_functions.linear_learning_algo import *
from nmz_helper_functions.loaders_and_savers import *
from nmz_helper_functions.loocv import *
from nmz_helper_functions.math_helper_functions import *
from nmz_helper_functions.predictions import *
from nmz_helper_functions.NmzModelParameters import *


if len(sys.argv) < 2:
    print("ERROR: Please provide a valid config file (JSON)")

config_filename = sys.argv[1]
nmz_model_params = load_config(config_filename)
nmz_model_params.check_parameters()
print(nmz_model_params)

loocv(nmz_model_params)