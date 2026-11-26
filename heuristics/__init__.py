from .planner_wrapper import get_planner_wrapper, symnet2ssipp_action, split_heuristic_names, write_heuristic_values, read_heuristic_values
from .planner_wrapper import setup as setup_planner_wrappers
from .ssipp_interface import PlannerExtensions

# Local use
from .planner_wrapper import prost2ssipp_state, flatten_3d

def extend_dataset(dataset, new_items):
	for k, v in new_items.items():
		dataset[k].update(v)

def compute_all_heuristics(states, planner_exts, index_map, state_h_names, action_h_names) -> dict:
	results = dict()
	for s in states:
		if s in results:
			continue
		atoms = prost2ssipp_state(s, index_map)
		print("Heuristics for state: " + str(atoms))
		h_state = planner_exts.compute_state_heuristics(atoms)
		if h_state is None:
			print("Failed to compute state heuristics")
			continue
		h_actions = planner_exts.compute_action_heuristics(atoms)
		if h_actions is None:
			print("Failed to compute action heuristics")
			continue
		results[s] = {name: h for name, h in zip(state_h_names + action_h_names, h_state + flatten_3d(h_actions))}
	return results

def read_prost_states(file):
	states = []
	with open(file, "r") as f:
		for line in f:
			row = line.split(":")
			states.append(row[1])
	return states
