import sys
from evaluator import Evaluator
from networks.symnet3 import ModelFactory
from networks.symnet3.policy_network_monitor import PolicyNetworkMonitor
from supervised import my_config, helper

class TrainEvaluator(Evaluator):

	# Load only network copy for all envs.
	def validate(self, policy_monitor) -> tuple[list[float], list[tuple]]:
		if self.num_threads == 1:
			results = policy_monitor.eval_policy(num_episodes=my_config.num_validation_episodes)
			ep_log = zip(policy_monitor.envs, results["ep_crewards"], results["ep_lengths"], results["ep_times"])
			return results["creward_means"], ep_log
		num_episodes = my_config.num_validation_episodes
		all_args = {env.get_instance_num():
			(policy_monitor.network, [env], num_episodes, i) 
				for i, env in enumerate(policy_monitor.envs)
		}
		results_all_instances = self.evaluate_all(all_args)
		ep_log = []
		means = []
		for env in policy_monitor.envs:
			results = results_all_instances[env.get_instance_num()]
			mean_creward = results["creward_means"][0]
			ep_crewards = results["ep_crewards"][0]
			ep_lengths = results["ep_lengths"][0]
			ep_times = results["ep_times"][0]
			ep_log.append((env, ep_crewards, ep_lengths, ep_times))
			means.append(mean_creward)
		return means, ep_log

	def create_policy_monitor(self, envs, network):
		return PolicyNetworkMonitor(envs=envs,
									network=network,
									domain=my_config.domain)

	def create_model_factory(self, ckpt_dir, env):
		import tensorflow as tf
		policynet_optim = tf.keras.optimizers.Adam(learning_rate=my_config.lr)
		#policynet_optim = tf.keras.optimizers.RMSprop(learning_rate=my_config.lr, rho=0.99, momentum=0.0, epsilon=1e-6)
		model_factory = ModelFactory(env.instance_parser, policynet_optim=policynet_optim)
		# Init network
		network = model_factory.create_network()
		network.init_network(env)
		model_factory.set_ckpt_network(ckpt_dir, network)
		return network, model_factory

	# Override
	def evaluate_once(self, network, test_envs, num_episodes, process_index):
		policy_monitor = self.create_policy_monitor(test_envs, network)
		print("In process:", process_index)
		results = policy_monitor.eval_policy(num_episodes=num_episodes)
		print("Rewards:", results["ep_crewards"])
		return results


class TestEvaluator(TrainEvaluator):

	# Loads several copies of the same network (one per env).
	def validate(self, ckpt_dir, test_instances) -> list[float]:
		all_args = {instance:
			(ckpt_dir, helper.make_envs([instance]), my_config.num_testing_episodes, i) 
				for i, instance in enumerate(test_instances)
		}
		results_all_instances = self.evaluate_all(all_args)
		rows = []
		for ins in test_instances:
			results = results_all_instances[ins]
			mean_creward = results["creward_means"][0]
			std_creward = results["creward_stds"][0]
			eps_crewards = results["ep_crewards"][0]
			time_means = results["time_means"][0]
			rows.append([ins, mean_creward, std_creward, time_means] + eps_crewards)
		return rows

	# Override.
	def evaluate_once(self, ckpt_dir, test_envs, num_episodes, process_index):
		if ckpt_dir:
			network, model_factory = self.create_model_factory(ckpt_dir, test_envs[0])
			# Load weights
			model_factory.load_ckpt(my_config.exact_checkpoint)
		else:
			network = None
		results = super().evaluate_once(network, test_envs, num_episodes, process_index)
		for env in test_envs:
			env.close()
		sys.stdout = sys.__stdout__
		return results
