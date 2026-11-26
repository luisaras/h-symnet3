import sys
from multi_train.envs import Evaluator
from multi_train.networks.symnet3 import ModelFactory, PolicyNetworkMonitor
from . import my_config, symnet3_config

def get_net_args(env):
	args = {}
	args["general_params"] = symnet3_config.general_params
	args["se_params"] = symnet3_config.se_params
	args["se_params"]["num_se"] = env.get_num_adjacency_list()
	args["se_params"]["num_edge_types"] = env.get_num_edge_types()
	args["ad_params"] = symnet3_config.ad_params
	args["ad_params"]["num_action_templates"] = env.get_num_action_types()
	args["ge_params"] = symnet3_config.ge_params
	args["tm_params"] = symnet3_config.tm_params
	return args

class TrainEvaluator(Evaluator):

	def evaluate(self, network, test_envs, num_episodes, process_index):
		policy_monitor = self.create_policy_monitor(test_envs, network)
		print("In process:", process_index)
		results = policy_monitor.eval_policy(num_episodes=num_episodes)
		print("Rewards:", results["ep_crewards"])
		return results

	def create_policy_monitor(self, envs, network):
		return PolicyNetworkMonitor(envs=envs,
									network=network,
									domain=my_config.domain)

	def create_model_factory(self, ckpt_dir, env):
		import tensorflow as tf
		policynet_optim = tf.keras.optimizers.Adam(learning_rate=my_config.lr)
		#policynet_optim = tf.keras.optimizers.RMSprop(learning_rate=my_config.lr, rho=0.99, momentum=0.0, epsilon=1e-6)
		model_factory = ModelFactory(get_net_args(env), policynet_optim=policynet_optim)
		# Init network
		network = model_factory.create_network()
		network.init_network(env)
		model_factory.set_ckpt_network(ckpt_dir, network)
		return network, model_factory

class TestEvaluator(TrainEvaluator):

	def evaluate(self, ckpt_dir, test_instance, num_episodes, process_index):
		test_envs = helper.make_envs([test_instance])
		print("Envs created.")
		network, model_factory = self.create_model_factory(ckpt_dir, test_envs[0])
		# Load weights
		model_factory.load_ckpt(my_config.exact_checkpoint)
		results = super().evaluate(network, test_envs, num_episodes, process_index)
		test_envs[0].close()
		sys.stdout = sys.__stdout__
		return results