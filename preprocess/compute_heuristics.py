#!/usr/bin/env python3
# =============================================================================
import sys, os, argparse, copy
from concurrent.futures import ProcessPoolExecutor

curr_dir_path = os.path.dirname(os.path.realpath(__file__))
root_path = os.path.abspath(os.path.join(curr_dir_path, ".."))
if root_path not in sys.path:
	sys.path = [root_path] + sys.path

from multi_train.rddl import InstanceParser
from multi_train.heuristics import planner_wrapper as pw
from multi_train.heuristics import SSiPPInterface, split_heuristic_names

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

def extend_dataset(dataset, new_items):
	for k, v in new_items.items():
		dataset[k].update(v)

def compute_all_heuristics(states, planner, index_map, h_names) -> dict:
	results = dict()
	for s in states:
		if s in results:
			continue
		atoms = pw.prost2ssipp_state(s, index_map)
		print("Heuristics for state: " + str(atoms))
		h_state = planner.compute_state_heuristics(atoms)
		if h_state is None:
			print("Failed to compute state heuristics")
			continue
		h_actions = planner.compute_action_heuristics(atoms)
		if h_actions is None:
			print("Failed to compute action heuristics")
			continue
		results[s] = {name: h for name, h in zip(h_names, h_state + pw.flatten_3d(h_actions))}
	return results

def read_prost_states(file):
	states = []
	with open(file, "r") as f:
		for line in f:
			row = line.split(":")
			states.append(row[1])
	return states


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
		actions = [pw.symnet2ssipp_action(a) for a in instance_parser.num_to_action]
		index_map = instance_parser.num_to_state
		states = read_prost_states(data_file)
		#planner = get_planner_wrapper(ppddl_file, problem, state_heuristics, action_heuristics, instance_parser).server.service

	planner = SSiPPInterface([ppddl_file], problem, state_heuristics, action_heuristics, actions)
	print("Computing heuristics for " + problem + "...", flush=True)
	results = compute_all_heuristics(states, planner, index_map, state_heuristics + action_heuristics)	
	if args.append:
		if not os.path.exists(save_file):
			print("No cache file: " + save_file)
		else:
			try:
				dataset = pw.read_heuristic_values(save_file)
				extend_dataset(results, dataset)
			except:
				print("Couldn't read cache: " + save_file)
	# Write results
	pw.write_heuristic_values(save_file, results)