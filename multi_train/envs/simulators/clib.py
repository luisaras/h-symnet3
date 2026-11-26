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


class ClibRDDLSimulator(RDDLSimulator):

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

		self.simlib = ctypes.CDLL(lib_copy_path)
		print("Loaded rddlsim library.")
		self.simlib.step.restype = ctypes.c_double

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
			self.simlib.parse(parsed_instance_file_ctype.value)
		except Exception as e:
			print("Error with the rddl sim library: ")
			print(e)

	def _get_next_state(self, s: tuple, a: int) -> tuple[tuple, float]:
		# Convert state and action to c-types
		array = (ctypes.c_double * len(s))(*s) # C array
		action = (ctypes.c_int)(a)
		# Call Simulator
		reward = self.simlib.step(array, len(s), action)
		#state = np.array(array, dtype=np.int8)
		return tuple(array), reward

	# Returns if it's a terminal state and how many missing steps until horizon
	def _is_done(self, s: tuple) -> tuple[bool, int]:
		if self._tstep > self.horizon:
			return True, 0
		elif self.termination_id >= 0:
			if s[self.termination_id] == 1:
				return True, self.horizon - self._tstep + 1
		return False, 0

	def seed(self, seed=None):
		self.np_random, seed = seeding.np_random(seed)
		return [seed]

	def reset(self, state: tuple = None) -> tuple[tuple, bool]:
		self._tstep = 1  # current time step
		if state is None:
			state = self.initial_state
		self._state = state
		done, _ = self._is_done(state)
		return state, done

	def lookahead(self, state: tuple, action_var: int) -> tuple[tuple, float, bool]:
		next_state, reward = self._get_next_state(state, action_var)
		done, steps = self._is_done(self._state)
		if done: # Only works for 0-reward goal
			reward *= (1 + steps)
		return next_state, reward, done

	def step(self, action_var: int) -> tuple[tuple, float, bool]:
		# Convert state and action to c-types
		self._state, reward = self._get_next_state(self._state, action_var)
		# Advance time step
		self._tstep = self._tstep + 1
		done, steps = self._is_done(self._state)
		if done: # Only works for 0-reward goal
			reward *= (1 + steps)
		return self._state, reward, done

	def close(self):
		self.simlib = None
		print("RDDL SIM CLOSED")

