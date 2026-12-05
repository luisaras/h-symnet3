import os, sys
from itertools import count

from . import SymNet3, symnet3_config

symnet3_args = {"general_params", "se_params", "ad_params", "ge_params", "tm_params"}

def get_net_args(graph):
	args = {}
	args["general_params"] = symnet3_config.general_params
	args["se_params"] = symnet3_config.se_params
	args["se_params"]["num_se"] = graph.get_num_adjacency_list()
	args["se_params"]["num_edge_types"] = graph.get_num_edge_types()
	args["ad_params"] = symnet3_config.ad_params
	args["ad_params"]["num_action_templates"] = graph.get_num_action_templates()
	args["ge_params"] = symnet3_config.ge_params
	args["tm_params"] = symnet3_config.tm_params
	return args

class ModelFactory:
	def __init__(self, graph, policynet_optim):
		self.args = get_net_args(graph)
		self.global_counter = count()
		self.policynet_optim = policynet_optim

		self.ckpt = None
		self.ckpt_manager = None

		self.total_num_updates = 0.0
		self.total_examples = 0.0

		self.total_episodes = 0.0
		self.num_complete = 0.0
		self.avg_steps = 0.0

	def set_ckpt_metadata(self, ckpt, ckpt_manager):
		self.ckpt = ckpt
		self.ckpt_manager = ckpt_manager

	def set_ckpt_network(self, ckpt_dir, network):
		import tensorflow as tf
		self.ckpt = tf.train.Checkpoint(
			network=network,
			policynet_optim=self.policynet_optim
		)
		self.ckpt_manager = tf.train.CheckpointManager(self.ckpt, ckpt_dir, 2000)

	def create_network(self):
		next(self.global_counter)
		return SymNet3(**dict((k, self.args[k]) for k in symnet3_args))

	def load_ckpt(self, ckpt_num=None):
		if self.ckpt_manager.latest_checkpoint:
			if ckpt_num:
				ckpt_path = f'{self.ckpt_manager._checkpoint_prefix}-{ckpt_num}'
				print(("Loading model checkpoint: {}".format(ckpt_path)))
				self.ckpt.restore(ckpt_path)
			else:
				print(("Loading model checkpoint: {}".format(self.ckpt_manager.latest_checkpoint)))
				self.ckpt.restore(self.ckpt_manager.latest_checkpoint)
		else:
			print("Training new model")

	def save_ckpt(self):
		ckpt_loc = self.ckpt_manager.save()
		print("Model saved at: " + ckpt_loc)
		return ckpt_loc

	def get_ckpt_num(self):
		ckpt = self.ckpt_manager.latest_checkpoint
		return ckpt.replace(self.ckpt_manager._checkpoint_prefix + "-", "")
