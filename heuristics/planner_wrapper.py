import sys, os, threading, rpyc, gc
from .ssipp_interface import num_heuristic_features, split_heuristic_names
from .problem_server import make_planner_server

wrappers = dict()
WRAPPER_TYPE = "start" # "on_demand" "null"
NORMALIZATION = "none"
def setup(wrapper_type, normalization):
	global WRAPPER_TYPE
	WRAPPER_TYPE = wrapper_type
	global NORMALIZATION
	NORMALIZATION = normalization

wrapper_dict_lock = threading.Lock()
def get_planner_wrapper(domain_folder, instance_name, heuristic_names, instance_parser):
	if instance_name in wrappers:
		return wrappers[instance_name]
	else:
		ppddl_file = os.path.join(domain_folder, "ppddl", instance_name + ".ppddl")
		state_h_names, action_h_names = split_heuristic_names(heuristic_names)
		kwargs = {
			"instance_name": instance_name,
			"state_heuristics": state_h_names,
			"action_heuristics": action_h_names,
			"instance_parser": instance_parser
		}
		with wrapper_dict_lock:
			if WRAPPER_TYPE == "null":
				wrapper = PlannerWrapper(**kwargs)
			else:
				kwargs["ppddl_file"] = ppddl_file
				wrapper = PlannerWrapper(**kwargs)
				if WRAPPER_TYPE == "start":
					wrapper.start_server()
			wrappers[instance_name] = wrapper
		return wrapper

def flatten_2d(l2):
	l = []
	for l1 in l2:
		l.extend(l1)
	return l

def flatten_3d(l3):
	l = []
	for l2 in l3:
		l.append(flatten_2d(l2))
	return l

def transpose(l):
	return list(map(list, zip(*l)))

def unflatten(l, n):
	k, m = divmod(len(l), n)
	return [l[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n)]

def symnet2ssipp_action(action: str):
	return action.replace(",", " ").replace("(", " ").replace(")", "")


def symnet2ssipp_state(state: list, var_names):
	"""Converts state list to a string format that SSiPP can read.
	var_names should convert an index to a RDDL fluent string."""

	# Prop format: "fluent_name arg1 arg2 argN" 
	format_props = []
	for i, val in enumerate(state):
		if val == 1 and var_names[i] != "terminated":
			# format: fluent_name(arg1,args2,argN)
			var = var_names[i].replace("(", " ").replace(")", "").replace(",", " ")
			format_props.append(var)
	format_props.sort()
	return ', '.join(format_props)


def prost2ssipp_state(state, var_names):
	s = [float(i) for i in state.split(",")]
	return symnet2ssipp_state(s, var_names)

def read_heuristic_values(file) -> dict:
	dataset = dict()
	with open(file, "r") as f:
		for line in f:
			row = line.split(":")
			state = row.pop(0)
			heuristics = dict()
			for i, h in enumerate(row):
				values = h.strip().split(",")
				name = values.pop(0)
				heuristics[name] = [float(v) for v in values]
			dataset[state] = heuristics
	return dataset

def write_heuristic_values(file, dataset: dict):
	# Write results
	with open(file, "w") as f:
		for s, heuristics in dataset.items():
			cols = [",".join([name] + list(map(str, h))) for name, h in heuristics.items()]
			f.write(":".join([s] + cols) + "\n")
		print("Heuristics cache file created: " + file)

class PlannerWrapper:
	def __init__(self, instance_name, state_heuristics, action_heuristics, instance_parser, ppddl_file=None):
		self.problem = instance_name
		self._ppddl_file = ppddl_file
		self._actions = [symnet2ssipp_action(a) for a in instance_parser.num_to_action] + ["noop"]
		self._var_names = instance_parser.num_to_state
		self._horizon = instance_parser.horizon
		self._state_h_names = state_heuristics
		self._action_h_names = action_heuristics
		self._h_max = None
		self._h_min = None
		self._state_cache = dict()
		self._action_cache = dict()
		self._server = None
		self._lock = threading.Lock()
		self._verbose = True

	def close(self):
		if self._server:
			self._server.stop()

	def start_server(self, state=None):
		if self._server is None:
			if self._ppddl_file is None:
				return False
			args = (self._ppddl_file, self.problem, self._state_h_names, self._action_h_names, self._actions)
			if self._verbose:
				if state is None:
					state_str = "None"
				else:
					state_str = ','.join(map(str, map(int, state)))
				print(f"Building server for problem {self.problem} on demand to compute state {state_str}")
			with self._lock:
				self._server = make_planner_server(*args)
		return True

	def get_num_state_heuristic_features(self):
		return num_heuristic_features(self._state_h_names)

	def get_num_action_heuristic_features(self): # Per action
		return num_heuristic_features(self._action_h_names)

	def add_cache(self, file):
		dim = self.get_num_state_heuristic_features()
		dim2 = self.get_num_action_heuristic_features()
		self.null_state_heuristics = [0] * dim
		self.null_action_heuristics = [[0] * dim2 for _ in self._actions]
		dataset = read_heuristic_values(file)
		dataset_state = dict()
		dataset_action = dict()
		for s, heuristics in dataset.items():
			atoms = prost2ssipp_state(s, self._var_names)
			dataset_state[atoms] = flatten_2d([heuristics[name] for name in self._state_h_names])
			dataset_action[atoms] = flatten_3d(transpose([unflatten(heuristics[name], len(self._actions)) for name in self._action_h_names]))
		self._state_cache.update(dataset_state)
		self._action_cache.update(dataset_action)
		if NORMALIZATION == 'max':
			if self._h_max is None:
				self._h_max = [0] * dim
				self._h_min = [float("inf")] * dim
			self.update_min_max(dataset_state)
			for values in dataset_state.values():
				self.normalize_min_max(values)
		elif NORMALIZATION == 'horizon':
			for values in dataset_state.values():
				for i in range(len(values)):
					values[i] /= self.horizon

	def update_min_max(self, dataset):
		dim = self.get_num_state_heuristic_features()
		for values in dataset.values():
			for i in range(dim):
				self._h_max[i] = max(self._h_max[i], values[i])
				self._h_min[i] = min(self._h_min[i], values[i])

	def normalize_min_max(self, values):		
		for i in range(len(values)):
			n = self._h_max[i] - self._h_min[i]
			if n > 0:
				values[i] = (values[i] - self._h_min[i]) / n 

	def get_state_heuristics(self, state: list, cache_only=False) -> list:
		atoms = symnet2ssipp_state(state, self._var_names)
		if atoms in self._state_cache:
			return self._state_cache[atoms]
		if cache_only:
			return self.null_state_heuristics
		if not self.start_server(state):
			return self.null_state_heuristics
		# Compute on the fly
		with self._lock:
			results = self._server.service.compute_state_heuristics(atoms)
			if isinstance(results, str):
				print(results)
				raise Exception("Server error")
			#results = rpyc.classic.obtain(remote_proxy)
			#results = map(int, heuristics.split(","))
			features = flatten_2d(results)
			if NORMALIZATION == 'max':
				self.normalize_min_max(features)
			elif NORMALIZATION == 'horizon':
				for i in range(len(features)):
					features[i] /= self.horizon
			if self._verbose:
				print(f"New state heuristics for env {self.problem} state {atoms}: {features}")
			self._state_cache[atoms] = features
			return features

	def get_action_heuristics(self, state: list, cache_only=False) -> list:
		atoms = symnet2ssipp_state(state, self._var_names)
		if atoms in self._action_cache:
			return self._action_cache[atoms]
		if cache_only:
			return self.null_action_heuristics
		if not self.start_server(state):
			return self.null_action_heuristics
		# Compute on the fly
		with self._lock:
			results = self._server.service.compute_action_heuristics(atoms)
			if isinstance(results, str):
				print(results)
				raise Exception("Server error")
			features = flatten_3d(transpose(results))
			if self._verbose:
				print(f"New action heuristics for env {self.problem} state {atoms}: {features}")
			self._action_cache[atoms] = features # one vector per action
			return features

	def get_ppddl_actions(self, atoms):
		self.start_server()
		with self._lock:
			results = self._server.service.get_actions(atoms)
			if isinstance(results, str):
				print(results)
				raise Exception("Server error")
			return results

	def get_ppddl_successors(self, atoms):
		self.start_server()
		with self._lock:
			results = self._server.service.get_successors(atoms)
			if isinstance(results, str):
				print(results)
				raise Exception("Server error")
			return results