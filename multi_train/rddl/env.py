# =============================================================================
# Gym-Like interface for best interoperability
# =============================================================================
import os, sys, json
import numpy as np

class Env(object):
	def __init__(self, simulator, instance_parser):
		self.sim = simulator
		self.instance_parser = instance_parser

	# Gym Interface

	def reset(self, seed=None, options=None):
		if seed is not None:
			self.sim.seed(seed)
		state, _, _ = self.sim.reset_state()
		return state, {}

	def step(self, action):
		state, reward, terminated, truncated = self.sim.transition(action)
		return state, reward, terminated, truncated, {}

	def close(self):
		self.sim.close()

	def render(self):
		pass

	# Action Info

	def get_attr(self, batch_size, name): # For getting any attribute in the instance parser class directly
		return [self.instance_parser.get_attr(name) for _ in range(batch_size)]

	def get_num_actions(self):
		return len(self.instance_parser.num_to_action)

	def get_action_num(self, name) -> str:
		if name == 'noop()': # PROST action
			return 0
		else:
			return self.instance_parser.action_to_num[name]

	def select_random_action(self, state) -> int:
		i = np.random.randint(0, self.get_num_actions())
		return i

	# Debug stuff

	def get_domain_name(self):
		return self.instance_parser.domain

	def get_instance_num(self):
		return self.instance_parser.instance

	def get_state_str(self, state):
		state_repr = self.instance_parser.get_state_repr(state)
		if type(state_repr) == dict:
			return json.dumps(state_repr, sort_keys=True, indent=4)
		else:
			return state_repr

	def get_action_str(self, action_var):
		return self.instance_parser.num_to_action[action_var]

	def __str__(self):
		return f"Env({self.instance_parser.domain}, {self.instance_parser.instance})"
