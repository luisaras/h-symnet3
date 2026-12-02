import sys, os, ctypes, tempfile, shutil
import numpy as np
import threading
from ..simulator import RDDLSimulator

curr_dir_path = os.path.dirname(os.path.realpath(__file__))

silent_parsing = True
_origstdout = sys.stdout
_oldstdout_fno = os.dup(sys.stdout.fileno())
stdout_lock = threading.Lock()

def redirect_stdout():
	# Redirects
	sys.stdout.flush() # <--- important when redirecting to files
	newstdout = os.dup(1)
	devnull = os.open(os.devnull, os.O_WRONLY)
	os.dup2(devnull, 1)
	os.close(devnull)
	sys.stdout = os.fdopen(newstdout, 'w')

def revert_stdout():
	sys.stdout = _origstdout
	sys.stdout.flush()
	os.dup2(_oldstdout_fno, 1)


class SymNetRDDLSimulator(RDDLSimulator):

	def __init__(self, instance_parser, truncate_episodes):
		super().__init__(instance_parser, truncate_episodes)
		self.initial_state = tuple(instance_parser.initial_state_values)

		lib_path = os.path.join(curr_dir_path, "clibxx.so")
		if not os.path.isfile(lib_path):
			raise FileNotFoundError("Lib file not found: " + lib_path)
		lib_copy_path = tempfile.NamedTemporaryFile().name
		shutil.copy2(lib_path, lib_copy_path)
		if not os.path.isfile(lib_copy_path):
			raise FileNotFoundError("Failed to copy lib file to: " + lib_copy_path)
		print("Copied rddlsim library: " + lib_path)

		self._simlib = ctypes.CDLL(lib_copy_path)
		print("Loaded rddlsim library.")
		self._simlib.step.restype = ctypes.c_double

		if silent_parsing:
			with stdout_lock:
				redirect_stdout()
				self._load_instance(instance_parser.parsed_instance_file)
				revert_stdout()
		else:
			self._load_instance(instance_parser.parsed_instance_file)

	def _load_instance(self, file: str):
		# Better without the explicit encoding
		parsed_instance_file_byteobject = file.encode()
		parsed_instance_file_ctype = ctypes.create_string_buffer(parsed_instance_file_byteobject, len(parsed_instance_file_byteobject))
		try:
			self._simlib.parse(parsed_instance_file_ctype.value)
		except Exception as e:
			print("Error with the rddl sim library: ")
			print(e)

	def _get_next_state(self, s: tuple, a: int) -> tuple[tuple, float]:
		# Convert state and action to c-types
		a += 1 # noop
		array = (ctypes.c_double * len(s))(*s) # C array
		action = (ctypes.c_int)(a)
		# Call Simulator
		reward = self._simlib.step(array, len(s), action)
		#state = np.array(array, dtype=np.int8)
		return tuple(array), reward

	def reset_state(self, state: tuple = None) -> tuple[tuple, bool, bool]:
		if state is None:
			state = self.initial_state
		return super().reset_state(state)

	def lookahead(self, state: tuple, action_var: int) -> tuple[tuple, float, bool]:
		next_state, reward = self._get_next_state(state, action_var)
		terminated, truncated, steps = self._is_done(next_state, self._tstep + 1)
		return next_state, reward * (1 + steps), terminated, truncated

	def close(self):
		self._simlib = None
		print("RDDL SIM CLOSED")

