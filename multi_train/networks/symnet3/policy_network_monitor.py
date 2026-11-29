import os, time, math
import numpy as np
from tqdm import tqdm

from multi_train.policy_monitor import PolicyMonitor

class PolicyNetworkMonitor(PolicyMonitor):
	def __init__(self, envs, network, domain, verbose=False):
		super().__init__(envs, domain, verbose)
		self.network = network

	def policy(self, env, state):
		if self.network is None:
			return super().policy(env, state)
		import tensorflow as tf
		if self.attn_maps is not None:
			logits, attn = self.network.policy_prediction([state], env, training=False,
				return_attn_coef=True)
			self.attn_maps.append((state, attn.numpy()))
		elif self.node_embs is not None:
			logits, node_emb = self.network.policy_prediction([state], env, training=False,
				return_attn_coef=False, return_node_emb=True)
			self.node_embs.append((state, node_emb))
		else:
			logits = self.network.policy_prediction([state], env, training=False)
		return env.select_best_action(state, tf.reshape(logits, [-1]))

	def eval_policy(self, num_episodes=5, get_attn_map=False, get_node_emb=False, cache_actions=True):
		self.attn_maps = [] if get_attn_map else None
		self.node_embs = []	if get_node_emb else None
		results = super().eval_policy(num_episodes, cache_actions and not get_attn_map)
		if get_attn_map:
			results["attn_maps"] = self.attn_maps
			self.attn_maps = None
		if get_node_emb:
			results["node_embs"] = self.node_embs
			self.node_embs = None
		return results
