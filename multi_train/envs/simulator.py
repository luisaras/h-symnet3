import numpy as np

class RDDLSimulator:
	def __init__(self, instance_parser, truncate_episodes):
		self._tstep = 1 # current time step
		self._state = None
		self.horizon = instance_parser.horizon
		if truncate_episodes:
			self.termination_id = instance_parser.get_termination_var_num()
		else:
			self.termination_id = -1

	def seed(self, seed=None):
		#self.np_random, seed = seeding.np_random(seed)
		return [seed]

	def reset(self, state: tuple = None) -> tuple[tuple, bool]:
		self._tstep = 1  # current time step
		return None, False

	def lookahead(self, state: tuple, action_var: int) -> tuple[tuple, float, bool]:
		return None, 0, False

	def step(self, action_var: int) -> tuple[tuple, float, bool]:
		pass

	def close(self):
		pass

	# UNUSED
	def mean_step(self, state: tuple, action_var: int, num_samples=50):
		expected_rew = 0.0
		next_state_l = []
		done_chance = 0
		for i in range(num_samples):
			next_state, reward, done = self.lookahead(state, action_var)
			if done: done_chance += 1
			next_state_l.append(np.array(next_state))
			expected_rew += reward
		next_state = np.mean(np.stack(next_state_l), axis=0)
		return next_state, expected_rew/num_samples, done_chance/num_samples
