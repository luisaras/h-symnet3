import os, sys

curr_dir_path = os.path.dirname(os.path.realpath(__file__))
parent_dir_path = os.path.abspath(os.path.join(curr_dir_path,"..",".."))
if parent_dir_path not in sys.path:
    sys.path = [parent_dir_path] + sys.path

from . import helper
from . import my_config
from .supervised_dataset import SupervisedDataset
from .evaluators import TrainEvaluator, TestEvaluator