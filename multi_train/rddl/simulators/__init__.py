from .symnet_sim import SymNetRDDLSimulator as Simulator
#from .pyrddl_sim import PyRDDLSimulator as Simulator

def make(instance_parser, truncate_episodes=True):
	return Simulator(instance_parser, truncate_episodes)