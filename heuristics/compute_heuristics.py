#!/usr/bin/env python3
# =============================================================================
import sys, os, argparse, copy
from concurrent.futures import ProcessPoolExecutor

curr_dir_path = os.path.dirname(os.path.realpath(__file__))
root_path = os.path.abspath(os.path.join(curr_dir_path, ".."))
if root_path not in sys.path:
	sys.path = [root_path] + sys.path

from heuristics import *
from multi_train.rddl import InstanceParser

def parse_arguments():
	parser = argparse.ArgumentParser()
	parser.add_argument("domain", help="name of the domain, e.g. navigation")
	parser.add_argument("instance", help="instance number")
	parser.add_argument("-b", "--benchmark", help="folder with domains",
		default="benchmarks")
	parser.add_argument("-l", "--dataset", help="folder with prost logs",
		default="data")
	parser.add_argument("-f", "--heuristics", help="heuristic features (lmc, hadd, hmax, lmca)",
		nargs="*", default=["lmc"])
	parser.add_argument("-a", "--append", help="load already precomputed heuristics",
		action="store_true")
	return parser.parse_args()

if __name__ == '__main__':
	args = parse_arguments()
	state_heuristics, action_heuristics = split_heuristic_names(args.heuristics)
	if args.domain == "test":
		# Sanity test
		problem = "navigation2x2-inst"
		index_map = ["at11", "at12", "at21", "at22"]
		states = ["1,0,0,0", "0,1,0,0", "0,0,1,0", "0,0,0,1"]
		actions = ["move-east", "move-west", "move-north", "move-south"]
		save_file = problem + ".csv"
		ppddl_file = problem + ".ppddl"
	else:
		problem = f'{args.domain}_inst_mdp__{args.instance}'
		ppddl_file = os.path.join(args.benchmark, args.domain, "ppddl", problem + ".ppddl")
		data_file = os.path.join(args.dataset, "datasets", args.domain, args.instance + ".csv")
		save_file = os.path.join(args.dataset, "heuristics", args.domain, args.instance + ".csv")
		print("Loading " + ppddl_file + "...", flush=True)
		# RDDL parser
		print("Parsing " + problem + "...", flush=True)
		instance_parser = InstanceParser(args.domain, args.instance,
			benchmark_folder=os.path.abspath(args.benchmark))
		actions = [symnet2ssipp_action(a) for a in instance_parser.num_to_action]
		index_map = instance_parser.num_to_state
		states = read_prost_states(data_file)
		#planner_exts = get_planner_wrapper(ppddl_file, problem, state_heuristics, action_heuristics, instance_parser).server.service

	planner_exts = SSiPPInterface([ppddl_file], problem, state_heuristics, action_heuristics, actions)
	print("Computing heuristics for " + problem + "...", flush=True)
	results = compute_all_heuristics(states, planner_exts, index_map, state_heuristics, action_heuristics)	
	if args.append:
		if not os.path.exists(save_file):
			print("No cache file: " + save_file)
		else:
			try:
				dataset = read_heuristic_values(save_file)
				extend_dataset(results, dataset)
			except:
				print("Couldn't read cache: " + save_file)
	# Write results
	write_heuristic_values(save_file, results)