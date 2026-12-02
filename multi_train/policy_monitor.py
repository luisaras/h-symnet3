import os, time, math
import numpy as np
from tqdm import tqdm

from multi_train.rddl import make_domain_printer

class PolicyMonitor(object):
	def __init__(self, envs, domain, verbose=False):
		self.domain = domain
		self.envs = envs
		self._verbose = verbose
		#self.graph_file = os.path.abspath(os.path.join(graph_file, "graphs"))
		self.graph_file = None

	# Default policy: random action
	def policy(self, env, state):
		return env.select_random_action(state)

	# Simulate one env.
	def simulate(self, env, num_episodes=5, cache_actions=True):
		if self._verbose:
			print("env = %d" % env.get_instance_num())
		env_crewards = []
		env_lengths = []
		env_times = []

		#  Update file name for plotting
		if self.graph_file is not None:
			dir_name = os.path.abspath(os.path.join(self.graph_file, str(env.get_instance_num())))
			os.makedirs(dir_name, exist_ok=True)

		for j in tqdm(range(num_episodes), desc=f'Simulating Env {env.get_instance_num()}'):
			state_action_cache = {}  # Caches actions so that a forward pass is not done each time
			initial_state, terminated, truncated = env.sim.reset_state()
			state = initial_state
			episode_reward = 0.0
			length = 0
			episode_start = time.time()
			if self._verbose:
				env_printer = make_domain_printer(env.instance_parser)
				print("----------------------------\n\n") 
			while not (terminated or truncated):
				#  Update file name for plotting
				if self.graph_file is not None:
					image_name = os.path.abspath(os.path.join(dir_name, f"{length}.png"))
					# TODO?
				if state in state_action_cache:
					action = state_action_cache[state]
				else:
					action = self.policy(env, state)
					if cache_actions:
						state_action_cache[state] = action
				# Env step
				next_state, reward, terminated, truncated, = env.sim.transition(action)
				if self._verbose:
					print("Timestep: ", length)
					state_str = env_printer.get_state_str(state)
					print("State: " + state_str)
					action_str = env_printer.get_action_str(action)
					print("Action taken:", action_str)
					print("Reward:", reward)
					print("--------------------------------------------------------------\n\n")
				episode_reward += reward
				length += 1
				state = next_state
			# Store this episode's stats
			env_crewards.append(episode_reward)
			env_lengths.append(length)
			env_times.append(time.time() - episode_start)

		return env_crewards, env_lengths, env_times

	# Simulate all envs.
	def eval_policy(self, num_episodes=5, cache_actions=True):
		start_time = time.time()
		mean_times = []
		mean_crewards = []
		mean_lengths = []
		std_crewards = []
		std_error_crewards = []
		crewards = []
		lengths = []
		times = []

		for env in self.envs:
			env_crewards, env_lengths, env_times = self.simulate(env, num_episodes, cache_actions)
			# Store this env's states
			crewards.append(env_crewards)
			lengths.append(env_lengths)
			times.append(env_times)
			# Average/std over episodes
			mean_creward = np.mean(env_crewards)
			mean_crewards.append(mean_creward)
			mean_length = np.mean(env_lengths)
			mean_lengths.append(mean_length)
			mean_time = np.mean(env_times)
			mean_times.append(mean_time)
			std_creward = np.std(env_crewards)
			std_crewards.append(std_creward)
			std_error_crewards.append(std_creward / math.sqrt(num_episodes))
			print("Instance:", env.get_instance_num(), "Mean reward:", mean_creward)

		total_time = time.time() - start_time

		print("\n==============")
		print("std_crewards = " + str(std_error_crewards))
		print("mean_crewards = " + str(mean_crewards))
		print("==============")

		results = dict(
			total_time=total_time,
			# Per instance
			creward_means=mean_crewards,
			creward_std_errors=std_error_crewards,
			creward_stds=std_crewards,
			length_means=mean_lengths,
			time_means=mean_times,
			# Per instance, per episode
			ep_crewards=crewards,
			ep_lengths=lengths,
			ep_times=times,
		)
		return results
