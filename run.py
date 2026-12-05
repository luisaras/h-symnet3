#!/usr/bin/env python3
# =============================================================================

import sys, os, io, ast, argparse, subprocess
from pathlib import Path

def parse_arguments():
	formatter = lambda prog: argparse.RawTextHelpFormatter(
		prog, max_help_position=35
	)
	parser = argparse.ArgumentParser(
		description="Run SymNet3.0 in the directory defined "
		"by environment variable SYMNET_ROOT.",
		formatter_class=formatter,
	)
	parser.add_argument("domain",				help="domain name",
		choices=["navigation", "ex_blocksworld", "triangle_tireworld"])
	parser.add_argument("--no_venv",       		help="run locally instead of using the symnet venv",
		action="store_true")

	benchmark = parser.add_argument_group(title="benchmark settings")

	benchmark.add_argument("-s",	   "--setting", help="instance set\n" +
													 '"debug": for quick sanity tests (uses debug instances)\n' +
													 'ippc: ippc instances\n' +
													 'det: deterministic instances\n' +
													 'lr: long-range instances\n' +
													 'suffix 1, 2, or 3: dataset size',
		default="ippc2",
		choices=["debug", "ippc1", "ippc2", "ippc3", "det2", "det3", "lr", "extra"])
	benchmark.add_argument("-b", "--base_dir", help="root dir for benchmark/data folders",
		default=".")

	model = parser.add_argument_group(title="model training/testing parameters")

	model.add_argument("-m",	     "--model", help="base model name",
		default="standard",
		choices=["standard", "lmc", "lmca"])
	model.add_argument("-d",	 "--model_dir", help="model directory",
		default="models")

	model.add_argument("-w",	 "--n_workers", help="number of eval workers", 
		type=int, default=1)
	model.add_argument("-t",	     "--train", help="number of train checkpoints (if none, it will only test trained models)\n" +
													 "the total number of epochs is the number of checkpoints time the checkpoint frequency (10)", 
		type=int, default=None)
	model.add_argument("-r",	   "--restore", help="load from specified checkpoint instead of training from scratch\n" +
													 "when -1, gets the last one if found (higher number)",
		nargs="?", default="", const="-1")

	heur = parser.add_argument_group(title="heuristic features parameters")

	heur.add_argument("-f",		"--heuristics", help="heuristic features (lmc, hadd, hmax)\n" +
													 "if unspecified, it's inferred from the model name",
		nargs="*", default=[])
	heur.add_argument("-x",		 "--n_samples", help="number of successor state samples (for state heuristic features)",
		type=int, default=0)
	heur.add_argument(			 	  "--norm", help="normalization",
		type=int, default=0)

	args = parser.parse_args()
	return args

def get_last_checkpoint(domain, exp_description, model_dir):
	model_name = f"{domain}_{exp_description}"
	model_dir = os.path.join(model_dir, model_name, "checkpoints") 
	last = -1
	for file in Path(os.path.abspath(model_dir)).glob("ckpt-*.index"):
		i = int(file.stem.replace("ckpt-", "").replace(".index", ""))
		if i > last:
			last = i
	return last

def get_env_var(name):
	try:
		return os.environ[name]
	except KeyError:
		return ""

def symnet3_env_cmd(cwd="."):
	cmd = ["podman"]
	if get_env_var("IS_WSL") == "true":
		gpu_flags=["--device", "\"nvidia.com/gpu=all\""]
		root = "/mnt"
	else:
		gpu_flags=["--device", "/dev/nvidia0",
			"--device", "/dev/nvidiactl",
			"--device", "/dev/nvidia-uvm",
			"-v", "/usr/lib/x86_64-linux-gnu/nvidia:/host-nvidia:ro",
			"--env", "LD_LIBRARY_PATH=/host-nvidia"]
		root = os.path.expanduser("~")
#		root = get_env_var("HOME")
#		cmd += ["--cdi-spec-dir=" + root + "/.config/cdi"]
	#cwd = os.path.abspath(".")
	cwd = os.path.abspath(os.path.join(os.environ.get('PWD', os.getcwd()), cwd))
	cmd += ["run", "--rm",
		"--env-host",
		"--userns=keep-id",
		"-v", root + ":" + root,
		"-w", cwd]
	cmd += gpu_flags
	cmd += ["symnet-env"]
	return cmd


def run_symnet3_env(cmd, cwd="."):
	env_cmd = symnet3_env_cmd(cwd)
	cmd = env_cmd + cmd
	try:
		#process = subprocess.run(cmd)
		#if process.stdout:
		#	print(process.stdout)
		with subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1, text=True) as process:
			for line in process.stdout:
				print(line, end="") # 'end=""' avoids adding double newlines
			# The exit code is available after the loop finishes
			return_code = process.wait()
			if return_code != 0:
				print(process.stderr)
	except subprocess.CalledProcessError as e:
		print(e.stdout)
		print(f"Command failed with exit code {e.returncode}")
		print(e.stderr)


def get_setting_instances(setting):
	if setting == "debug":
		return (251, 253, 254, 255)
	elif setting == "ippc1":
		return (1, 4, 5, 11)
	elif setting == "ippc2":
		return (1, 31, 41, 51)
	elif setting == "ippc3":
		return (1, 201, 211, 251)
	elif setting == "lr":
		return (1001, 2001, 2101, 2301)
	elif setting == "det2":
		return (255, 285, 295, 305)
	elif setting == "det3":
		return (255, 455, 465, 505)
	else:
		raise Exception("setting not defined: " + str(setting))


if __name__ == "__main__":
	args = parse_arguments()

	i = get_setting_instances(args.setting)
	if args.model == "lmc":
		args.heuristics = ["lmc"]
	elif args.model == "lmca":
		args.heuristics = ["lmc", "lmca"]

	args.model = args.setting + "_" + args.model
	train_instances = f"range({i[0]}, {i[1]})"
	val_instances = f"range({i[1]}, {i[2]})"
	test_instances = f"range({i[2]}, {i[3]})"

	if args.n_samples >= 1:
		args.model += "-x" + str(args.n_samples)
	
	model_dir = os.path.abspath(os.path.join("multi_train", "supervised", args.model_dir))
	base_dir = os.path.abspath(args.base_dir)
	benchmark_dir = os.path.join(base_dir, "benchmarks")
	trajectory_dir = os.path.join(base_dir, "data", "datasets")
	heuristics_dir = os.path.join(base_dir, "data", "heuristics")

	config_file = os.path.join("supervised", "temp_config.py")
	with open(os.path.join("multi_train", config_file), "w") as file:
		file.write(f"domain = '{args.domain}'\n")
		file.write(f"setting = '{args.setting}'\n")
		file.write(f"model_dir = '{model_dir}'\n")
		file.write(f"benchmark_folder = '{benchmark_dir}'\n")
		file.write(f"trajectory_dataset_folder = '{trajectory_dir}'\n")
		file.write(f"heuristics_dataset_folder = '{heuristics_dir}'\n")
		if args.train:
			file.write(f"test_instance = ','.join([str(i) for i in {val_instances}])\n")
			file.write(f"train_instance = ','.join([str(i) for i in {train_instances}])\n")
			file.write(f"train_ckpts = {args.train}\n")
		else:
			file.write(f"train_instance = ''\n")
			file.write(f"test_instance = ','.join([str(i) for i in {test_instances}])\n")
		file.write(f"exp_description = '{args.model}'\n")
		ckpt = get_last_checkpoint(args.domain, args.model, args.model_dir)
		if args.restore != "":
			file.write(f"use_pretrained = True\n")
			exact_ckpt = int(args.restore)
			if exact_ckpt >= 0:
				ckpt = exact_ckpt
		else:
			file.write(f"use_pretrained = False\n")
		if ckpt >= 0:
			file.write(f"exact_checkpoint = '{ckpt}'\n")
		else:
			file.write(f"exact_checkpoint = None\n")
		if args.heuristics:
			heuristics = ",".join([f"'{h}'" for h in args.heuristics])
			print("Using heuristics: " + heuristics)
			file.write(f"heuristics = [{heuristics}]\n")
			if "cache" in args.model:
				file.write(f"init_heuristics = 'null'\n")
			if "norm0" in args.model:
				file.write(f"heuristic_normalization = 'horizon'\n")
			elif "norm1" in args.model:
				file.write(f"heuristic_normalization = 'max'\n")
		file.write(f"heuristic_samples = {args.n_samples}\n")
		file.write(f"num_threads = {args.n_workers}\n")

	script_file = "train" if args.train else "test"
	cmd = ["python3", "-m", f"supervised.{script_file}", config_file]
	if args.no_venv: 
		print(" ".join(["cd", "multi_train", ";"] + cmd))
	else:
		run_symnet3_env(cmd, "multi_train")