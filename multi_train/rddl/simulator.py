import numpy as np

class RDDLSimulator:
	def __init__(self, instance_parser, truncate_episodes):
		print(f"Loading simulator for {instance_parser.domain} instance {instance_parser.instance}")
		self._tstep = 1 # current time step
		self._state = None
		self._horizon = instance_parser.horizon
		if truncate_episodes:
			self._termination_id = instance_parser.get_termination_var_num()
		else:
			self._termination_id = -1

	def set_seed(self, seed=None):
		#self.np_random, seed = seeding.np_random(seed)
		return [seed]

	def reset_state(self, state: tuple = None) -> tuple[tuple, bool, bool]:
		self._tstep = 1  # current time step
		self._state = state
		terminated, truncated, _ = self._is_done(state, 1)
		return state, terminated, truncated

	def lookahead(self, state: tuple, action_var: int) -> tuple[tuple, float, bool, bool]:
		next_state, reward = state, 0
		terminated, truncated, steps = self._is_done(next_state, self._tstep + 1)
		return next_state, reward * (1 + steps), terminated, truncated

	# UNUSED
	def lookahead_mean(self, state: tuple, action_var: int, num_samples=50) -> tuple[tuple, float, bool, bool]:
		expected_rew = 0.0
		next_state_l = []
		terminated_chance = 0
		for i in range(num_samples):
			next_state, reward, terminated, _ = self.lookahead(state, action_var)
			if terminated: terminated_chance += 1
			next_state_l.append(np.array(next_state))
			expected_rew += reward
		next_state = np.mean(np.stack(next_state_l), axis=0)
		truncated = self._tsteps + 1 >= self._horizon
		return next_state, expected_rew/num_samples, terminated_chance/num_samples, truncated

	def transition(self, action_var: int) -> tuple[tuple, float, bool, bool]:
		self._state, reward, terminated, truncated = self.lookahead(self._state, action_var)
		self._tstep += 1
		return self._state, reward, terminated, truncated

	# Returns if it's a terminal state and how many missing steps until horizon
	def _is_done(self, state: tuple, t: int) -> tuple[bool, bool, int]:
		truncated = t > self._horizon
		terminated = False
		steps = 0
		if self._termination_id >= 0:
			if state[self._termination_id] == 1:
				terminated = True
				steps = self._horizon - t
		return terminated, truncated, steps

	def close(self):
		pass
