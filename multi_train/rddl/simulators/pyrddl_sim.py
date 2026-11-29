import re
from pyRDDLGym import RDDLEnv
from ..simulator import RDDLSimulator

class PyRDDLSimulator(RDDLSimulator):

	def __init__(self, instance_parser, truncate_episodes):
		super().__init__(instance_parser, truncate_episodes)
		self._env = RDDLEnv(instance_parser.domain_file, instance_parser.instance_file)
		self._action_keys = [rddl_str_to_gym_key(a) for a in instance_parser.num_to_action[1:]]
		self._var_numbers = {rddl_str_to_gym_key(v): i for v, i in instance_parser.state_to_num.items()}
		self._num_vars = instance_parser.num_state_vars

	def _set_internal_state(self, state: tuple):
		# 1. Access the underlying simulator state dictionary
		# Keys are string representations of the grounded fluents
		internal_state = self._env._simulator._state
		# 2. Manually overwrite specific state fluents
		for gym_key, i in self._var_numbers.items():
			internal_state[gym_key] = state[i]

	def _gym_obs_to_tuple(self, obs: dict) -> tuple:
		s = [0] * len(self._var_numbers)
		for gym_key, val in obs.items():
			if gym_key in self._var_numbers:
				i = self._var_numbers[gym_key]
				if isinstance(val, bool):
					s[i] = 1.0 if val else 0.0
				else:
					s[i] = float(val)
		return tuple(s)

	def _num_to_gym_action(self, action_var: int):
		action = {key: False for key in self._action_keys}
		if action_var > 0:
			gym_key = self._action_keys[action_var-1]
			action[gym_key] = True
		return action

	def _step_wrap(self, action_var: int) -> tuple[tuple, float, bool, bool]:
		action = self._num_to_gym_action(action_var)
		obs, reward, terminated, truncated, _ = self._env.step(action)
		state = self._gym_obs_to_tuple(obs)
		terminated2, truncated2, steps = self._is_done(state, self._tstep + 1)
		return state, reward * (1 + steps), terminated or terminated2, truncated or truncated2

	def reset_state(self, state: tuple = None) -> tuple[tuple, bool, bool]:
		obs, _ = self._env.reset()
		if state is None:
			state = self._gym_obs_to_tuple(obs)
		else:
			self._set_internal_state(state)
		return super().reset_state(state)

	def lookahead(self, state: tuple, action_var: int):
		self._set_internal_state(state)
		state, reward, terminated, truncated = self._step_wrap(action_var)
		self._set_internal_state(self._state)
		return state, reward, terminated, truncated

	def transition(self, action_var: int) -> tuple[tuple, float, bool, bool]:
		self._state, reward, terminated, truncated = self._step_wrap(action_var)
		self._tstep = self._tstep + 1
		return self._state, reward, terminated, truncated

	def close(self):
		self._env.close()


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

