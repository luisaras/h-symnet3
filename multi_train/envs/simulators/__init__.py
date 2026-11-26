from .clib import ClibRDDLSimulator

def make(instance_parser, truncate_episodes=True):
	return ClibRDDLSimulator(instance_parser, truncate_episodes)