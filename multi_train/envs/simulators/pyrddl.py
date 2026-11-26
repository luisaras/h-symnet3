import re
from pyRDDLGym import RDDLEnv
from ..simulator import RDDLSimulator

class PyRDDLSimulator(RDDLSimulator):

	def __init__(self, instance_parser):
		super().__init__(instance_parser, truncate_episodes)
		self._env = RDDLEnv(instance_parser.domain_file, instance_parser.instance_file)
		self.num_vars = instance_parser.num_state_vars
		self.action_names = instance_parser.num_to_action
		self.var_numbers = instance_parser.state_to_num

	def _set_state(self, state: tuple):
		# 1. Access the underlying simulator state dictionary
		# Keys are string representations of the grounded fluents
		internal_state = self._env._simulator._state
		# 2. Manually overwrite specific state fluents
		for rddl_str, i in self.var_numbers.items():
			gym_key = rddl_str_to_gym_key(rddl_str)
			internal_state[gym_key] = state[i]

	def _gym_obs_to_tuple(self, obs):
		s = [0] * self.num_vars
		for gym_key, val in obs.items():
			rddl_str = gym_key_to_rddl_str(gym_key)
			i = self.var_numbers[rddl_str]
			s[i] = val
		return tuple(s)

	def _step_wrap(self, action_var: int):
		rddl_str = self.action_names[action_var]
		gym_key = rddl_str_to_gym_key(rddl_str)
		obs, reward, terminated, truncated, _ = self._env.step(gym_key)
		s = self._gym_obs_to_tuple(obs)
		if self._tstep > self.horizon:
			truncated = True
		if self.termination_id >= 0 and s[self.termination_id] == 1:
			terminated = True
			reward *= self.horizon - self._tstep + 2
		return s, reward, terminated or truncated

	def lookahead(self, state: tuple, action_var: int):
		self._set_state(state)
		s, r, done = self._step_wrap(action_var)
		self._set_state(self._state)
		return s, r, done

	def step(self, action_var):
		self._tstep = self._tstep + 1
		s, r, done = self._step_wrap(action_var)
		self._state = s
		return s, r, done

	def reset(self, state: tuple) -> tuple:
		self._tstep = 1
		obs, _ = self._env.reset()
		if state is None:
			self._state = self._gym_obs_to_tuple(obs)
		else:
			self._state = state
			self._set_state(state)
		return self._state, False


def rddl_str_to_gym_key(rddl_string: str) -> str:
	# Remove all whitespace from the string
	clean_str = rddl_string.replace(" ", "")
	
	# Check if the action has parameters (contains parentheses)
	match = re.match(r"^([\w-]+)\((.+)\)$", clean_str)
	if not match:
		# It's a scalar action with no arguments (e.g., "push")
		return clean_str
		
	fluent_name, args_block = match.groups()
	
	# Split individual objects by commas
	objects = args_block.split(",")
	
	# Combine using pyRDDLGym's specific underscore syntax
	return f"{fluent_name}___{'__'.join(objects)}"

# --- Tests ---
#print(rddl_str_to_gym_key("push"))				 # Output: push
#print(rddl_str_to_gym_key("velocity(car1)"))		# Output: velocity___car1
#print(rddl_str_to_gym_key("move(obj1, obj2)"))	  # Output: move___obj1__obj2
#print(rddl_str_to_gym_key("load(robot1, box3, a)")) # Output: load___robot1__box3__a

def gym_key_to_rddl_str(gym_key: str) -> str:
    # Check if the key contains the triple underscore separator
    if "___" not in gym_key:
        # It's a scalar state fluent with no parameters
        return gym_key
        
    # Split the base fluent name from the parameters block
    fluent_name, args_block = gym_key.split("___", 1)
    
    # Split individual objects using the double underscore separator
    objects = args_block.split("__")
    
    # Reconstruct the text format without any spaces
    return f"{fluent_name}({','.join(objects)})"

# --- Tests ---
#print(gym_key_to_rddl_str("temperature"))                 # Output: temperature
#print(gym_key_to_rddl_str("pos___car1"))                  # Output: pos(car1)
#print(gym_key_to_rddl_str("link___nodeA__nodeB"))         # Output: link(nodeA,nodeB)
#print(gym_key_to_rddl_str("grid___x1__y2__z3"))           # Output: grid(x1,y2,z3)

