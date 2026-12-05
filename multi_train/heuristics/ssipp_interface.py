# ASNet code.
import importlib
import sys, os, re, subprocess
from weakref import proxy, ProxyTypes

def weak_ref_to(obj):
	"""Create a weak reference to object if object is not a weak reference. If
	object is a weak reference, then return that reference unchanged."""
	if obj is None or isinstance(obj, ProxyTypes):
		return obj
	return proxy(obj)

class StateHeuristic:
	def __init__(self, planner_exts, heuristic_name):
		print(f"Initializing heuristic evaluator {heuristic_name}... ", flush=True)
		self.ssipp_problem = planner_exts.ssipp_problem
		self.heuristic = planner_exts.init_heuristic(heuristic_name)
		print(heuristic_name + " initialized.", flush=True)

	def eval_state(self, atoms):
		ssipp_state = self.ssipp_problem.get_intermediate_state(atoms)
		return [int(self.heuristic.value(ssipp_state))]

class Cutter:
	# ssipp appends -prob-j to an action name to signify that it is the j-th
	# (determinised) outcome of the original action. -prob-j-prec-i is used for
	# the j-th determinised outcome of the i-th (disjunctive) case.

	act_re = re.compile(r'^(\(.+?\))(?:-(?:prob|prec|c)-\d+)*$')

	def __init__(self, planner_exts):
		self.lm_cut = planner_exts.init_heuristic("lm-cut")
		# we cache cuts forever
		self.cut_cache = {}

	def real_action_name(self, act_name):
		match = self.act_re.match(act_name)
		if match is None:
			raise ValueError("Couldn't parse action name '%s'" % act_name)
		group, = match.groups()
		return group

	def get_action_cuts(self, ssipp_state):
		if ssipp_state not in self.cut_cache:
			cuts_value = self.lm_cut.valueAndCuts(ssipp_state)
			new_cuts = []
			for cut in cuts_value.cuts:
				new_cut = frozenset(
					self.real_action_name(name) for name in cut)
				new_cuts.append(new_cut)
			self.cut_cache[ssipp_state] = new_cuts
		return self.cut_cache[ssipp_state]


def strip_parens(thing):
    """Convert string of form `(foo bar baz)` to `foo bar baz` (i.e. strip
    leading & trailing parens). More complicated than it should be b/c it does
    safety checks to catch my bugs :)"""
    assert len(thing) > 2 and thing[0] == "(" and thing[-1] == ")", \
        "'%s' does not look like it's surrounded by parens" % (thing,)
    stripped = thing[1:-1]
    #assert "(" not in stripped and ")" not in stripped, \
    #    "parens in '%s' aren't limited to start and end" % (thing,)
    return stripped


class LMCutDataGenerator:
	DIM = 3
	"""Adds 'this is in a disjunctive cut'-type flags to propositions."""
	#dim_names = ['in-any-cut', 'in-singleton-cut', 'in-last-cut']
	IN_ANY_CUT = 0
	IN_SINGLETON_CUT = 1
	# The last cut contains actions helpful actions at the current state, and
	# the first cut contains the final goal-achieving action. That's just a
	# convention in my SSiPP wrapper, of course.
	IN_LAST_CUT = 2

	def __init__(self, planner_exts, actions):
		print(f"Initializing action heuristic evaluator lm-cut... ", flush=True)
		self.ssipp_problem = planner_exts.ssipp_problem
		self.cutter = Cutter(planner_exts)
		self._actions = []
		self._action_map = dict()
		for action in actions[:-1]: # remove noop
			self._actions.append(action.replace("(", "-").replace(")", "").replace(" ", "-"))
		print("action lm-cut initialized.", flush=True)

	def update_action_map(self, ssipp_actions):
		for ssipp_action in ssipp_actions:
			if ssipp_action in self._action_map:
				continue
			for idx, action in enumerate(self._actions):
				if action in ssipp_action:
					self._action_map[ssipp_action] = idx

	def eval_actions(self, atoms):
		ssipp_state = self.ssipp_problem.get_intermediate_state(atoms)
		cuts = self.cutter.get_action_cuts(ssipp_state)
		in_unary_cut = set()
		in_any_cut = set()
		ssipp_actions = set()
		for cut in cuts:
			cut = frozenset(strip_parens(a).replace(" ","-") for a in cut)
			if len(cut) == 1:
				in_unary_cut.update(cut)
			if len(cut) >= 1:
				# all actions in cuts (unary cuts or not) end up here
				in_any_cut.update(cut)
			ssipp_actions.update(cut)
		if cuts:
			in_last_cut = {strip_parens(a).replace(" ","-") for a in cuts[-1]}
		else:
			in_last_cut = set()
		self.update_action_map(ssipp_actions)
		out_vec = [ [0] * 3 for _ in self._actions]
		for act_name in ssipp_actions:
			idx = self._action_map[act_name]
			if act_name in in_unary_cut:
				out_vec[idx][self.IN_SINGLETON_CUT] = 1
			if act_name in in_any_cut:
				out_vec[idx][self.IN_ANY_CUT] = 1
			if act_name in in_last_cut:
				out_vec[idx][self.IN_LAST_CUT] = 1
		return out_vec

class ActionCountDataGenerator:
    """Counts number of times each action has been executed so far."""
    extra_dim = 1
    dim_name = 'action_count'
    dim_names = [dim_name]
    requires_memory = True

    def __init__(self, problem_meta):
        self.problem_meta = weak_ref_to(problem_meta)

    def get_extra_data_with_memory(self, this_cstate, prev_cstate, prev_act,
                                   is_init_cstate):
        if is_init_cstate:
            return np.zeros((len(this_cstate.acts_enabled), self.extra_dim))
        # FIXME: this is a really dumb way to do things; I should be keeping
        # track of this separately & passing it into ALL memory-based
        # functions. Also I should keep aux_data as 2D instead of 1D, since
        # that's less error-prone. Fix this if I ever need to do it again.
        extra_dim = max(prev_cstate._aux_data_interp_to_id.values()) + 1
        old_aux_reshaped = prev_cstate.aux_data.reshape((-1, extra_dim))
        prev_dim_id = prev_cstate._aux_data_interp_to_id[self.dim_name]
        # get previous count vector & increment relevant count by 1
        aux_data_1d = old_aux_reshaped[:, prev_dim_id].copy()
        act_id = self.problem_meta.act_unique_id_to_index(
            prev_act.unique_ident)
        aux_data_1d[act_id] += 1
        aux_data_2d = aux_data_1d.reshape((-1, 1))
        return aux_data_2d


class SSiPPInterface(object):
	"""Wrapper to hold references to SSiPP and MDPSim modules, and references
	to the relevant loaded problems (like the old ModuleSandbox). Mostly
	keeping this because it makes it convenient to pass stuff around, as I
	often need SSiPP and MDPSim at the same time."""

	state_heur_map = {
	  "lmc": "lm-cut"
	}

	action_heur_map = {
	  "lmca": LMCutDataGenerator
	}

	def __init__(self,
				 ppddl_files, # instance + domain
				 instance_name,
				 state_heuristics,
				 action_heuristics,
				 actions):
		import ssipp
		# SSiPP stuff
		print(f"Initializing {instance_name} PPDDL problem...", flush=True)
		for file in ppddl_files:
			ssipp.readPDDLFile(file)
		self.ssipp = ssipp
		self.ssipp_problem = ssipp.init_problem(instance_name)
		if self.ssipp_problem == None:
			raise Exception("Error while initializing the instance: " + instance_name)
		# this leaks for some reason; will store it here so I don't have to reconstruct
		self.ssp = ssipp.SSPfromPPDDL(self.ssipp_problem)
		print(f"PPDDL {instance_name} initialized.", flush=True)

		self._loaded_heuristics = dict()
		self._state_heuristics = []
		self._action_heuristics = []
		for h in state_heuristics:
			name = SSiPPInterface.state_heur_map[h]
			self._state_heuristics.append(StateHeuristic(weak_ref_to(self), name))
		for h in action_heuristics:
			HeuristicClass = SSiPPInterface.action_heur_map[h]
			self._action_heuristics.append(HeuristicClass(weak_ref_to(self), actions))
		self._cache_state = dict()
		self._cache_action = dict()
		self._statics = None

	def init_heuristic(self, name):
		if name in self._loaded_heuristics:
			return self._loaded_heuristics[name]
		else:
			heuristic = self.ssipp.createHeuristic(self.ssp, name)
			self._loaded_heuristics[name] = heuristic
			return heuristic

	def compute_state_heuristics(self, atoms):
		if len(self._state_heuristics) == 0:
			return []
		elif atoms in self._cache_state:
			return self._cache_state[atoms]
		else:
			values = [heur.eval_state(atoms + self.get_statics(atoms)) for heur in self._state_heuristics]
			self._cache_state[atoms] = values
			return values

	def compute_action_heuristics(self, atoms):
		if len(self._action_heuristics) == 0:
			return []
		elif atoms in self._cache_action:
			return self._cache_action[atoms]
		else:
			values = [heur.eval_actions(atoms + self.get_statics(atoms)) for heur in self._action_heuristics]
			self._cache_action[atoms] = values
			return values

	def get_init_state(self):
		return self.ssipp_problem.string_repr(self.ssp.s0())

	def get_statics(self, atoms):
		if self._statics is not None:
			return self._statics
		s0 = strip_parens(self.get_init_state()).split(") (")
		atoms = atoms.split(",")
		fluents = set()
		for a in atoms:
			fluents.add(a.strip().split()[0])
		statics = []
		for s in s0:
			if s.split()[0] not in fluents:
				statics.append(s)
		if len(statics) > 0:
			self._statics = "," + ",".join(statics)
		else:
			self._statics = ""
		return self._statics

	def get_actions(self, atoms):
		ssipp_state = self.ssipp_problem.get_intermediate_state(atoms)
		return self.ssp.applicableActions(ssipp_state)

	def get_successors(self, atoms):
		ssipp_state = self.ssipp_problem.get_intermediate_state(atoms)
		actions = self.ssp.applicableActions(ssipp_state)
		successors = dict()
		for action in actions:
			successors[action] = self.ssipp.successors(ssipp_state, action)
		return successors


def num_heuristic_features(heuristic_names):
	total = 0
	for h in heuristic_names:
		if h in SSiPPInterface.state_heur_map:
			total += 1
		else:
			c = SSiPPInterface.action_heur_map[h]
			total += c.DIM
	return total

def split_heuristic_names(heuristic_names):
	state_heur = []
	action_heur = []
	for name in heuristic_names:
		if name in SSiPPInterface.state_heur_map:
			state_heur.append(name)
		else:
			action_heur.append(name)
	return state_heur, action_heur
