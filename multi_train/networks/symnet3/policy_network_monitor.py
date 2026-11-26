import os, time, math
import numpy as np
from tqdm import tqdm

from multi_train.envs import PolicyMonitor

class PolicyNetworkMonitor(PolicyMonitor):
	def __init__(self, envs, network, domain, verbose=False):
		super().__init__(envs, domain, verbose)
		self.network = network
		self.attn_maps = []
		self.node_embs = []

	def predict_action(self, env, state, get_attn_map, get_node_emb):
		import tensorflow as tf
		if get_attn_map:
			logits, attn = self.network.policy_prediction([state], env, training=False,
				return_attn_coef=True)
			self.attn_maps.append((state, attn.numpy()))
		elif get_node_emb:
			logits, node_emb = self.network.policy_prediction([state], env, training=False,
				return_attn_coef=False, return_node_emb=True)
			self.node_embs.append((state, node_emb))
		else:
			logits = self.network.policy_prediction([state], env,training=False)
		return env.select_best_action(state, tf.reshape(logits, [-1]))

	def eval_policy(self, num_episodes=5, get_attn_map=False, get_node_emb=False, cache_actions=True):
		if self.network is None:
			return super().eval_policy(num_episodes, cache_actions)
		
		policy = lambda env, state: self.predict_action(env, state, get_attn_map, get_node_emb)

		self.attn_maps.clear()
		self.node_embs.clear()
		results = self.simulate_all(policy, num_episodes, cache_actions and not get_attn_map)

		if get_attn_map:
			results["attn_maps"] = self.attn_maps
		if get_node_emb:
			results["node_embs"] = self.node_embs
		return results
