from .model_factory import ModelFactory

class Worker(object):
	def __init__(self, worker_id, domain, envs, global_network,
			model_factory, lock, policy_monitor=None, summary_writer=None):
		self.worker_id = worker_id
		self.domain = domain
		self.envs = envs
		self.model_factory = model_factory
		self.global_network = global_network
		self.summary_writer = summary_writer
		self.current_instance = 0
		self.state = None
		self.local_network = model_factory.create_network()
		self.local_network.init_network(self.envs[0])
		self.lock = lock
		self.policy_monitor = policy_monitor

		# ! Only for academic advising
		self.degree_completed = False
		self.steps_taken = 0

		if self.policy_monitor is not None:
			self.policy_monitor.network = self.local_network
		self.copy_global_params()

		self.masks = [None, None]

	def copy_global_params(self, acquire_lock=True):
		if not acquire_lock:
			self.local_network.copy_params(self.global_network)
			return
		self.lock.acquire()
		self.local_network.copy_params(self.global_network)
		self.lock.release()

	def eval_policy_net(self, num_episodes=5, graph_file=None, get_attn_map=False, get_node_emb=False):
		self.copy_global_params()
		return self.policy_monitor.eval_policy(num_episodes, get_attn_map, get_node_emb, cache_actions=True)