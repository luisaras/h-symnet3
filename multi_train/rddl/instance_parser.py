import copy
import os
import re
import numpy as np
import sys
import functools
from functools import partial
from copy import deepcopy

class InstanceParser(object):
    def __init__(self, domain="navigation", instance="1", benchmark_folder=""):
        self.domain = domain
        self.instance = instance

        self.domain_folder = os.path.join(benchmark_folder, domain)
        self.domain_file = os.path.join(self.domain_folder, "rddl", domain + "_mdp.rddl")
        self.instance_file = os.path.join(self.domain_folder, "rddl", domain + "_inst_mdp__" + instance + ".rddl")
        self.parsed_instance_file = os.path.join(self.domain_folder, "parsed", domain + "_inst_mdp__" + instance)

        # Read domain description
        try:
            with open(self.domain_file) as f:
                self.domain_file_str = f.readlines()
        except UnicodeDecodeError as e:
            with open(self.domain_file, encoding="ISO-8859-1") as f:
                self.domain_file_str = f.readlines()
        # Read instance description
        with open(self.instance_file) as f:
            self.instance_file_str = f.read()

        # Contains information about action preconditions, and hashing
        if os.path.isfile(self.instance_file):
            with open(self.parsed_instance_file) as f:
                self.parsed_instance_file_str = f.read()
        else:
            raise ValueError(f"File {self.instance_file} doesn't exist. Run './prepare_instance.py {domain} {instance}' first.")

        # SF: state-fluent
        # AF: action-fluent
        # NF: non-fluent
        self.sf_info = [] # (fluent name, param types)
        self.af_info = [] # (fluent name, param types)
        self.nf_info = [] # (fluent name, param types)
        self.type_names = []
        self.object_types = {} # map from object name to type name
        self.nf_values = {} # list of (args, value) per non-fluent
        self.parse_rddl_files()

        self.var_info = []
        self.var_to_num = {} # mapping from var to numbers
        self.action_info = []
        self.action_to_num = {} # mapping from action to numbers
        self.formulae = {}
        self.formulae_str = {}
        self.read_parsed_file()


    def read_parsed_file(self):
        p = "##"  # Values of p are hard-coded in PROST. Should not be changed.
        for l in self.parsed_instance_file_str.splitlines():
            if (p == "## horizon"):
                self.horizon = int(l)
            elif (p == "## number of actions"
                and self.domain != 'academic_advising'):
                num_act = int(l)
            elif (p == "## number of action fluents"
                and self.domain == 'academic_advising'):
                num_act = int(l) + 1
            elif (p == "## number of det state fluents"):
                num_det = int(l)
            elif (p == "## number of prob state fluents"):
                num_prob = int(l)
            elif (p == "## initial state"):
                self.initial_state_values = [int(i) for i in l.split()]
                break
            p = l
        self.num_state_vars = num_det + num_prob  # number of state variables
        self.num_actions = num_act - 1 # doesn't include noop

        psr = self.parsed_instance_file_str[
            self.parsed_instance_file_str.find("#####TASK##### Here") +
            len("#####TASK##### Here"):self.parsed_instance_file_str.find(
                "#####ACTION FLUENTS#####")].strip().split(
            "## initial state\n")[1]
        psr = psr.strip().split("\n")
        self.initial_state = list(map(int, psr[0].strip().split(' '))) # Extract the initial state of the variables from the instance

        self.action_info = [('noop', 0, [])] + [None] * self.num_actions
        action_fluent_num = { a[0]: i for i, a in enumerate(self.af_info) }
        actions_str = self.parsed_instance_file_str[
            self.parsed_instance_file_str.find("#####ACTION FLUENTS#####") +
            len("#####ACTION FLUENTS#####"):self.parsed_instance_file_str.find(
                "#####DET STATE FLUENTS AND CPFS#####")].strip().split(
                    "## index\n")[1:]
        actions_str = [i.strip().split('\n') for i in actions_str] # Extract information about all actions from the instance file
        for ac in actions_str:
            action_num = int(ac[0]) + 1 # Constrct the mapping ({'move-east': 1, 'move-north': 2, 'move-south': 3, 'move-west': 4})
            action_name = ac[2].replace(' ', '')
            self.action_to_num[action_name] = action_num
            params = []
            if "(" in action_name:
                action_name = action_name.split("(")
                fluent_name = action_name[0]
                params = []
                for o in action_name[1].split(")")[0].split(","):
                    params.append(o)
            else:
                fluent_name = action_name
            fluent_num = action_fluent_num[fluent_name]
            self.action_info[action_num] = (action_name, fluent_num, params)

        det_str = self.parsed_instance_file_str[
                self.parsed_instance_file_str.find(
                    "#####DET STATE FLUENTS AND CPFS#####") +
                len("#####DET STATE FLUENTS AND CPFS#####"):
                self.parsed_instance_file_str.find(
                    "#####PROB STATE FLUENTS AND CPFS#####")].strip().split(
            "## index\n")[1:]
        det_str = [i.strip().split('\n') for i in det_str]  # Deterministic state fluents
        prob_str = self.parsed_instance_file_str[
                        self.parsed_instance_file_str.find(
                            "#####PROB STATE FLUENTS AND CPFS#####") +
                        len("#####PROB STATE FLUENTS AND CPFS#####"):
                        self.parsed_instance_file_str.find("#####REWARD#####")].strip().split(
            "## index\n")[1:]
        prob_str = [i.strip().split('\n') for i in prob_str]  # Probability Transitions

        self.var_info = [None] * self.num_state_vars
        state_fluent_num = { s[0]: i for i, s in enumerate(self.sf_info) }
        for var in det_str + prob_str:
            # Construct the mapping from states to nums
            var_num = int(var[11])
            var_name = var[2].replace(' ', '')
            formula = var[9].strip()
            self.var_to_num[var_name] = var_num
            params = []
            if "(" in var_name:
                var_name = var_name.split("(")
                fluent_name = var_name[0]
                params = []
                for o in var_name[1].split(")")[0].split(","):
                    params.append(o)
            else:
                fluent_name = var_name
            fluent_num = state_fluent_num[fluent_name]
            self.var_info[var_num] = (var_name, fluent_num, params, formula)
            self.formulae[var_num] = self.get_partial_formula(formula)

        # Getting reward formula
        self.reward_str = self.parsed_instance_file_str[
                        self.parsed_instance_file_str.find(
                            "#####REWARD#####\n## formula") +
                        len("#####REWARD#####\n## formula"):
                        self.parsed_instance_file_str.find("## min\n")].strip()

        self.reward_min = float(self.parsed_instance_file_str[
                        self.parsed_instance_file_str.find(
                            "## min\n") +
                        len("## min\n"):
                        self.parsed_instance_file_str.find("## max\n")].strip())

        self.reward_max = float(self.parsed_instance_file_str[
                        self.parsed_instance_file_str.find(
                            "## max\n") +
                        len("## max\n"):
                        self.parsed_instance_file_str.find("## independent from actions\n")].strip())
        self.reward_formula = self.get_partial_formula(self.reward_str)

 
    def parse_rddl_files(self):  # Parse the domain and instance files
        for line in self.domain_file_str:  # For all lines in the domain definition file
            line = line.strip()
            line = line[:line.find('//')].strip()
            if 'object' in line:  # Append possible objects in a list
                self.type_names.append(line[:line.find(':')].strip())
            elif '-fluent' in line:
                values = line[line.find('{') + 1:line.find('}')].split(',')  # Characteristics of the non-fluent
                var = line[:line.find(':')].strip()  # Name of the non-fluent (CONNECTED, REBOOT PROB)
                default = values[-1][values[-1].find("=") + 1:].strip()  # Default Value of the non-fluent

                type_val = None
                if values[-2].strip() == 'real':
                    default = float(default)
                    type_val = float
                elif values[-2].strip() == 'bool':
                    if default == 'false':
                        default = 0
                    else:
                        default = 1
                    type_val = bool
                if '(' in var:
                    name = var[:var.find('(')].strip()
                    param_types = var[var.find('(') + 1:var.find(')')].strip().replace(' ', '').split(",")
                else:
                    name = var.strip()
                    param_types = []
                if 'state-fluent' in line:
                    self.sf_info.append((name, type_val, default, param_types))
                if 'action-fluent' in line:
                    self.af_info.append((name, type_val, default, param_types))
                else:
                    self.nf_info.append((name, type_val, default, param_types))
        
        for type_name in self.type_names:  # Object types (Computer in sysadmin)
            c = re.findall('{0} : {{.*?}}'.format(type_name), self.instance_file_str)[0]
            # Find all objects of that type
            objects = c[c.find("{") + 1:c.find("}")].split(',')
            for name in objects:  # Add them to this dict
                name = name.strip()
                self.object_types[name] = type_name

        for name, val_type, default, param_types in self.nf_info:
            if len(param_types) == 0:
                continue
            if name not in self.nf_values:
                self.nf_values[name] = []
            if val_type is bool:  # Only for boolean non-fluents
                # Check what object has this boolean non-fluent set to true
                pr = re.findall('{}\(.*?;'.format(name), self.instance_file_str)  
                for c in pr:
                    node = c[c.find("(") + 1:c.find(")")].replace(" ", "")
                    args = node.split(',')
                    value = 1 - default
                    self.nf_values[name].append((args, value)) # Set it to true
            else:
                pr = re.findall('{}\(.*\) = [-+]?[0-9]*\.?[0-9]+'.format(name), self.instance_file_str)
                for c in pr:
                    node = c[c.find("(") + 1:c.find(")")].replace(" ", "")
                    args = node.split(',')
                    float(c.split("=")[-1].strip(";"))
                    self.nf_values[name].append((args, value)) # Set it to true

        return

        # I don't know what this part is for
        transition_zero_nf_values = []
        reward_zero_nf_values = []
        zero_nf_values = []
        #self.domain_file_str = functools.reduce(lambda a, b: a + b, self.domain_file_str)
        cpfs_index = self.domain_file_str.find("cpfs")
        cpfs_end = self.domain_file_str[cpfs_index:].find("};") + cpfs_index
        cpfs = self.domain_file_str[cpfs_index:cpfs_end]
        precond_index = self.domain_file_str.find("state-action-constraints")
        if precond_index >= 0:
            precond_end = self.domain_file_str[precond_index:].find("};") + precond_index
            precond = self.domain_file_str[precond_index:precond_end]
            reward_index = precond_end
        else:
            precond = ""
            reward_index = cpfs_end
        reward_index += self.domain_file_str[reward_index:].find("reward = ")
        reward_end = self.domain_file_str[reward_index:].find(";") + reward_index
        reward = self.domain_file_str[reward_index:reward_end]
        for nf, _, default, param_types in sorted(self.nf_info):
            if len(param_types) > 0: continue
            pr = re.findall('{} = [-+]?[0-9]*\.?[0-9]+'.format(nf), self.instance_file_str)
            if nf not in cpfs and nf not in precond:
                if len(pr) == 0:
                    reward_zero_nf_values.append(float(default))
                    zero_nf_values.append(float(default))
                else:
                    reward_zero_nf_values.append(float(pr[0].split()[2]))
                    zero_nf_values.append(float(pr[0].split()[2]))
            elif nf not in reward:
                if len(pr) == 0:
                    transition_zero_nf_values.append(float(default))
                    zero_nf_values.append(float(default))
                else:
                    transition_zero_nf_values.append(float(pr[0].split()[2]))
                    zero_nf_values.append(float(pr[0].split()[2]))
            else:
                if len(pr) == 0:
                    transition_zero_nf_values.append(float(default))
                    reward_zero_nf_values.append(float(default))
                    zero_nf_values.append(float(pr[0].split()[2]))
                else:
                    transition_zero_nf_values.append(float(pr[0].split()[2]))
                    reward_zero_nf_values.append(float(pr[0].split()[2]))
                    zero_nf_values.append(float(pr[0].split()[2]))
        del cpfs, reward, precond

    
    def get_attr(self, attr):
        if attr not in self.__dict__.keys():
            raise KeyError("Wrong attr")
        return self.__dict__[attr]


    def get_termination_var_num(self):
        if "terminated" in self.var_to_num:
            termination_id = self.var_to_num["terminated"]
            print("Termination var: ", termination_id)
            return termination_id
        else:
            return -1   

    def represents_float(self, s):
        try:
            float(s)
            return True
        except ValueError:
            return False

    def remove_last_occurrence(self, lst, element):
        """
        Removes the last occurrence of a given element in a list (modifies list in-place).
        Raises same exception than lst.index(element) if element can not be found.
        """
        try:
            del lst[len(lst) - lst[::-1].index(element) - 1]
            return True
        except:
            return False

    def st(self, x, state, actions):
        return state[int(x)]

    def act(self, x, state, actions):
        return actions[int(x)]

    def const(self, x, state, actions):
        return x

    def summation(self, operands, state, actions):
        ans = 0
        for o in operands:
            ans += o(state, actions)
        return ans

    def multiplication(self, operands, state, actions):
        ans = 1
        for o in operands:
            ans *= o(state, actions)
        return ans

    def subtraction(self, operands, state, actions):
        return operands[0](state, actions) - operands[1](state, actions)

    def division(self, operands, state, actions):
        return operands[0](state, actions) / operands[1](state, actions)

    def logicalAND(self, operands, state, actions):
        ans = True
        for o in operands:
            ans = ans and o(state, actions)
        return ans

    def logicalOR(self, operands, state, actions):
        ans = False
        for o in operands:
            ans = ans or o(state, actions)
        return ans

    def logicalNOT(self, operands, state, actions):
        return not (operands[0](state, actions))

    def bernoulli(self, operands, state, actions):
        return (operands[0](state, actions))

    def exponent(self, operands, state, actions):
        return np.exp(operands[0](state, actions))

    def equalTo(self, operands, state, actions):
        return operands[0](state, actions) == operands[1](state, actions)

    def greaterThanEqualTo(self, operands, state, actions):
        return operands[0](state, actions) >= operands[1](state, actions)

    def lessThanEqualTo(self, operands, state, actions):
        return operands[0](state, actions) <= operands[1](state, actions)

    def switch(self, operands, state, actions):
        for j in range(0, len(operands), 2):
            # If condition is true return value
            if operands[j](state, actions):
                return operands[j+1](state, actions)

    def get_partial_formula(self, str):
        # Add brackets as delimitters
        str = '(' + str + ')'
        stack = []

        # Constructing the current operation
        curr_op = ""
        # print(str)

        to_remove = False

        # Traverse in reverse order
        for c in str[::-1]:
            # print(stack)

            if c == ')':

                # If extra ')' is present
                if to_remove:
                    self.remove_last_occurrence(stack, ')')
                    to_remove = False

                # Push closing bracket
                curr_op = ""
                stack.append(c)
                continue

            elif c == '(' or c == ' ':

                # current operator
                curr_op = curr_op[::-1]
                # print(curr_op)

                # If float/int
                if self.represents_float(curr_op):
                    stack.append(float(curr_op))
                else:
                    if curr_op == "$s":
                        o1 = stack.pop()
                        # This is always a unary operator
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.st, o1))

                    elif curr_op == "$c":
                        o1 = stack.pop()
                        # This is always a unary operator
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.const, o1))

                    elif curr_op == "$a":
                        o1 = stack.pop()
                        # This is always a unary operator
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.act, int(o1) + 1))

                    elif curr_op == "+":
                        # print("Found +")
                        curr = stack.pop()
                        lst = []
                        # Evaluate until ')'
                        while curr != ')':
                            lst.append(curr)
                            curr = stack.pop()
                        stack.append(partial(self.summation, lst))

                    elif curr_op == "-":
                        # print("Found -")
                        o1 = stack.pop()
                        o2 = stack.pop()
                        # This is always a binary operator
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.subtraction, [o1, o2]))

                    elif curr_op == "/":
                        # print("Found /")
                        o1 = stack.pop()
                        o2 = stack.pop()
                        # This is always a binary operator
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.division, [o1, o2]))

                    elif curr_op == "*":
                        curr = stack.pop()
                        lst = []
                        # Evaluate until ')'
                        while curr != ')':
                            lst.append(curr)
                            curr = stack.pop()
                        stack.append(partial(self.multiplication, lst))

                    elif curr_op == "and":
                        # Apply until )
                        curr = stack.pop()
                        lst = []
                        # Evaluate until ')'
                        while curr != ')':
                            lst.append(curr)
                            curr = stack.pop()
                        stack.append(partial(self.logicalAND, lst))

                    elif curr_op == "or":
                        curr = stack.pop()
                        lst = []
                        # Evaluate until ')'
                        while curr != ')':
                            lst.append(curr)
                            curr = stack.pop()
                        stack.append(partial(self.logicalOR, lst))

                    elif curr_op == "~":
                        o1 = stack.pop()
                        # This is always a unary operator
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.logicalNOT, [o1]))

                    elif curr_op == "Bernoulli":
                        # print("Found Bernoulli")
                        o1 = stack.pop()
                        # This is always a unary operator
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.bernoulli, [o1]))

                    elif curr_op == "exp":
                        # print("Found exp")
                        # This is always a unary operator
                        o1 = stack.pop()
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.exponent, [o1]))

                    elif curr_op == "==":
                        # print("Found ==")
                        # This is always a binary operator
                        o1 = stack.pop()
                        o2 = stack.pop()
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.equalTo, [o1, o2]))

                    elif curr_op == ">=":
                        # print("Found >=")
                        # This is always a binary operator
                        o1 = stack.pop()
                        o2 = stack.pop()
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.greaterThanEqualTo, [o1, o2]))

                    elif curr_op == "<=":
                        # print("Found <=")
                        # This is always a binary operator
                        o1 = stack.pop()
                        o2 = stack.pop()
                        if stack[len(stack) - 1] == ')':
                            stack.pop()
                        stack.append(partial(self.lessThanEqualTo, [o1, o2]))

                    elif curr_op == "switch":
                        # print("Found switch")

                        # Getting the last ')'
                        idx = len(stack) - 1 - stack[::-1].index(')')

                        # Traversing conditions and values in reverse order
                        lst = stack[idx + 1:][::-1]

                        # Delete extra ')'
                        del stack[idx:]
                        stack.append(partial(self.switch, lst))

                    elif curr_op == ":":
                        pass
                    elif curr_op == "":
                        # If extra bracket is to be removed
                        if to_remove:
                            self.remove_last_occurrence(stack, ')')
                            to_remove = False
                    else:
                        # Operation not found
                        raise ValueError("Operation not found " + curr_op)
                curr_op = ""
                if c == '(':
                    # If extra ')' is present
                    to_remove = True
            else:
                curr_op += c
                # No extra ')' present
                to_remove = False
        # print(len(stack))
        return stack.pop()

    def compute_expected_step(self, state, action):
        # Make next state and call get_processed input to get next
        next_state = np.array(state, dtype=np.float32)
        actions = [0] * self.get_num_actions()
        actions[action] = 1
        reward = self.reward_formula(state, actions)
        for (i, node) in enumerate(state):
            next_state[i] = self.var_info[i][3](state, actions)
        return next_state, reward

    def compute_transition_prob(self, state, action, next_state):
        prob = 1.0
        bernoulli_probs, _ = self.compute_expected_step(state, action)
        for i, state_var in enumerate(next_state):
            if state_var == 1:
                prob *= (bernoulli_probs[i])
            else:
                prob *= (1 - bernoulli_probs[i])
        return prob
