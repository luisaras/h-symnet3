import os, sys, shutil, csv
import numpy as np
from datetime import datetime

from heuristics import setup_planner_wrappers, get_planner_wrapper
from rddl import simulators
from networks.symnet3 import symnet3_config
from networks.symnet3.instance_graph import InstanceGraph
from networks.symnet3.graph_env import GraphEnv
from supervised import my_config

def load_config_mods(file, module):
	with open(file, "r") as f:
		file_content = f.read()
		exec(file_content, globals(), module.__dict__)

def load_config(file=None):
	if file:
		load_config_mods(file, my_config)
	load_net_config(my_config.net_config)

def load_net_config(net_config=None):
	if net_config:
		load_config_mods(net_config, symnet3_config)
	if not my_config.add_aux_loss: # SymNet2.0 config
		symnet3_config.se_params["use_preprocess_layer"] = False
		symnet3_config.se_params["num_preprocess"] = 4 # Filter size in each GAT
		symnet3_config.se_params["num_postprocess"] = 4 # Filter size in each GAT
		symnet3_config.se_params["use_distance_mat"] = False
		symnet3_config.se_params["use_preprocess_layer"] = False

def get_instance_names():
	train_instances, test_instances = [], []
	for instance_num in my_config.train_instance.strip().split(","):
		instance = "{}".format(instance_num)
		train_instances.append(instance)
	for instance_num in my_config.test_instance.strip().split(","):
		instance = "{}".format(instance_num)
		test_instances.append(instance)
	return train_instances, test_instances

def make_envs(instances):
	if my_config.heuristics:
		setup_planner_wrappers(my_config.init_heuristics, my_config.heuristic_normalization)
	envs = []
	for instance in instances:
		graph = InstanceGraph(my_config.domain, instance, my_config.benchmark_folder,
			remove_dbn=my_config.remove_dbn,
			split_dbn=my_config.split_dbn,
		)
		simulator = simulators.make(graph, my_config.truncate_episodes)
		planner_wrapper = None
		if my_config.heuristics:
			problem = my_config.domain + "_inst_mdp__" + instance
			planner_wrapper = get_planner_wrapper(graph.domain_folder, problem, 
				my_config.heuristics, graph)
			h_file = os.path.join(my_config.heuristics_dataset_folder,
				my_config.domain, 
				instance + '.csv')
			planner_wrapper.add_cache(h_file)
		envs.append(GraphEnv(simulator, graph, planner_wrapper,
			repeat_graph_nf=my_config.repeat_graph_nf,
			use_type_encoding=my_config.use_type_encoding,
			heuristic_samples=my_config.heuristic_samples,
		))
	return envs

def failsafe():
	print("================================================================")
	print("domain = " + my_config.domain)
	print("model_dir = " + my_config.model_dir)
	print("train_instance = " + my_config.train_instance)
	print("test_instance = " + my_config.test_instance)
	print("t_max = " + str(my_config.t_max))
	print()
	print("symnet3_params = " + str(symnet3_config.ge_params))
	print("================================================================")
	input()


def write_content(file_path, content):
	try:
		with open(file_path, 'a') as f:
			f.write(content)
	except OSError as e:
		print("Error writing file: " + str(file_path), file=sys.stderr)
		raise e

def copy_files_into(src_paths, dst_path):
	with open(os.path.abspath(dst_path), "a") as dst:
		for src_path in src_paths:
			dst.write("\n")
			with open(os.path.abspath(src_path), "r") as src:
				shutil.copyfileobj(src, dst)

def backup_settings(model_dir, config_file=None):
	py_source = os.path.join(model_dir, "source_")
	shutil.copy(os.path.abspath("my_config.py"), py_source + "my_config.py")
	if config_file:
		copy_files_into([config_file], py_source + "my_config.py")
	#shutil.copy(os.path.abspath("policy_monitor.py"), py_source + "policy_monitor.py")
	#shutil.copy(os.path.abspath("networks/symnet3/symnet3.py"), py_source + "symnet3.py")
	shutil.copy(os.path.abspath("symnet3_config.py"), py_source + "symnet3_config.py")
	if my_config.net_config:
		copy_files_into([my_config.net_config], py_source + "symnet3_config.py")

def restore_settings(model_dir):
	py_source = os.path.join(model_dir, "source_")
	config = py_source + "my_config.py"
	if os.path.exists(config):
		load_config(config)
	net_config = py_source + "symnet3_config.py"
	if os.path.exists(net_config):
		load_net_config(net_config)

def get_model_dir(config_file, create=False):
	model_name = f"{my_config.domain}_{my_config.exp_description}"
	model_dir = os.path.abspath(os.path.join(my_config.model_dir, model_name))
	checkpoint_dir = os.path.join(model_dir, "checkpoints")
	#train_summary_path = os.path.join(model_dir, "train_summaries")
	#val_summary_path = os.path.join(model_dir, "val_summaries")
	log_file = os.path.join(model_dir, "meta_logging.csv")
	if create:
		os.makedirs(model_dir, exist_ok=True)
		os.makedirs(checkpoint_dir, exist_ok=True)
		if my_config.restore_config:
			backup_settings(model_dir, config_file)
		#os.makedirs(os.path.join(model_dir, "instances"), exist_ok=True)
		log_header = "# init: " + str(datetime.now()) + "\n"
		log_header += ("ckpt," + my_config.test_instance).replace(",", "\tins ") + "\n"
		write_content(log_file, log_header)
	else:
		if not os.path.exists(checkpoint_dir):
			print("Model does not exist: " + checkpoint_dir)
			print("Using random policy.")
			return None, None, None
	return model_dir, checkpoint_dir, log_file

def log_checkpoint_rewards(log_file, creward_means, ckpt):
	rewards_str = "\t".join([str(mr) for mr in creward_means])
	write_content(log_file, f"{ckpt}   \t{rewards_str}\n")

def read_checkpoint_rewards(log_file):
	with open(log_file, 'r') as f:
		best_ckpt, best_rew = 1, -1000000
		lines = f.readlines()
		i = len(lines) - 1
		if i < 2:
			return [] # No checkpoints
		while i > 0 and not lines[i].startswith("# init"):
			i -= 1
		ins = lines[i+1]
		return lines[i+2:], ins.count("\t") - 1

def find_best_checkpoint(log_file):
	ckpts, n = read_checkpoint_rewards(log_file)
	best_rew = -1000000
	best = None
	for line in ckpts:
		toks = line.split("\t")
		ckpt = toks[0].strip()
		toks = toks[1:n]
		rew = np.mean([float(x) for x in toks])
		if rew > best_rew:
			best_rew = rew
			best = ckpt
	return best

def write_checkpoint_results(save_path, ckpt_log, ep_log):
    # Log loss and total rewards.
    with open(save_path + "_losses.csv", 'w') as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["epoch", "ins", "time", "loss"])
        writer.writerows(ckpt_log)
    with open(save_path + "_rewards.csv", 'w') as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["ins", "reward", "len", "time"])
        for (env, crewards, lengths, times) in ep_log:
        	writer.writerows([(env.get_instance_num(), r, l, t) for r, l, t in zip(crewards, lengths, times)])

def write_test_results(csv_file, log):
    with open(csv_file, 'a', newline='') as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["ins", "mean", "std", "time"] + [f"ep{i+1:02}" for i in range(my_config.num_testing_episodes)] )
        writer.writerows(log)