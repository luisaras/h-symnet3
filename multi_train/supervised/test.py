#!/usr/bin/env python3
# =============================================================================
import os, sys

curr_dir_path = os.path.dirname(os.path.realpath(__file__))
parent_dir_path = os.path.abspath(os.path.join(curr_dir_path,"..",".."))
if parent_dir_path not in sys.path:
    sys.path = [parent_dir_path] + sys.path

from multi_train.supervised import *

def test(model_dir, ckpt_dir):
    import tensorflow as tf
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
    tf.keras.backend.set_floatx('float64')
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1" # Don't use GPU for inference

    _, test_instances = helper.get_instance_names()
    log = TestEvaluator(my_config.num_threads).validate(ckpt_dir, test_instances)

    if model_dir is None:
        csv_file = "random_results.csv"
    else:
        csv_file = os.path.abspath(os.path.join(model_dir, "results.csv"))
    helper.write_test_results(csv_file, log)
    print("Saved results on file " + csv_file)

def main(config_file):
    helper.load_config(config_file)
    model_dir, ckpt_dir, log_file = helper.get_model_dir(config_file)
    if model_dir is None:
        my_config.exact_checkpoint = None
    else:
        if my_config.restore_config:
            helper.restore_settings(model_dir)
        if my_config.exact_checkpoint is None:
            my_config.exact_checkpoint = helper.find_best_checkpoint(log_file)
        print("Exact checkpoint:", my_config.exact_checkpoint)
    test(model_dir, ckpt_dir)

if __name__ == '__main__':
    config_file = sys.argv[1] if len(sys.argv) > 1 else None
    main(config_file)