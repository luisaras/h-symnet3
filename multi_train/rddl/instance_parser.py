import copy
import os, pdb
import re
import numpy as np
import sys
import functools
from functools import partial
from copy import deepcopy
from tabulate import tabulate
import json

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
                domain_file_lines = f.readlines()
        except UnicodeDecodeError as e:
            with open(self.domain_file, encoding="ISO-8859-1") as f:
                domain_file_lines = f.readlines()
        # Read instance description
        with open(self.instance_file) as f:
            instance_file_str = f.read()

        # Contains information about action preconditions, and hashing
        if os.path.isfile(self.instance_file):
            with open(self.parsed_instance_file) as f:
                parsed_instance_file_str = f.read()
        else:
            raise ValueError(f"File {self.instance_file} doesn't exist. Run './prepare_instance.sh {domain} {instance}' first.")

        self.domain_object_types = []  # types of objects in domain file
        self.object_name_to_type = {}  # object -> type
        self.state_fluents = [] # (name, val_type, default, params)
        self.non_fluents = [] # (name, val_type, default, params)
        self.action_fluents = [] # (name, val_type, default, params)
        self.parse_domain_file(domain_file_lines)

        self.action_to_num = {} # mapping from action to number
        self.state_to_num = {} # mapping from state var to number
        self.formulae = {}
        self.formulae_str = {}
        self.state_objects = set()
        self.action_objects = set()
        self.read_parsed_file(parsed_instance_file_str)

        self.transition_nf_values = []
        self.reward_nf_values = []
        self.non_fluent_values = {}
        self.unpara_nf_values = []
        self.parse_instance_file(instance_file_str)


    def read_parsed_file(self, file_str):
        p = "##"  # Values of p are hard-coded in PROST. Should not be changed.
        for l in file_str.splitlines():
            if (p == "## horizon"):
                self.horizon = int(l)
            elif (p == "## number of action fluents"):
                num_act = int(l)
            elif (p == "## number of det state fluents"):
                num_det = int(l)
            elif (p == "## number of prob state fluents"):
                num_prob = int(l)
            elif (p == "## initial state"):
                self.initial_state_values = [int(i) for i in l.split()]
                break
            p = l
        self.num_state_vars = num_det + num_prob  # number of state variables
        self.num_actions = num_act # includes noop

        psr = file_str[
            file_str.find("#####TASK##### Here") +
            len("#####TASK##### Here"):file_str.find(
                "#####ACTION FLUENTS#####")].strip().split(
            "## initial state\n")[1]
        psr = psr.strip().split("\n")
        self.initial_state = list(map(int, psr[0].strip().split(' '))) # Extract the initial state of the variables from the instance
        
        action_str = file_str[
            file_str.find("#####ACTION FLUENTS#####") +
            len("#####ACTION FLUENTS#####"):file_str.find(
                "#####DET STATE FLUENTS AND CPFS#####")].strip().split(
                    "## index\n")[1:]
        action_str = [i.strip().split('\n') for i in action_str] # Extract information about all actions from the instance file
        
        self.num_to_action = [None] * self.num_actions
        for ac in action_str:
            name = ac[2].replace(' ', '')
            num = int(ac[0]) # Constrct the mapping ({'move-east': 1, 'move-north': 2, 'move-south': 3, 'move-west': 4})
            self.action_to_num[name] = num
            self.num_to_action[num] = name
        
        det_str = file_str[
                file_str.find(
                    "#####DET STATE FLUENTS AND CPFS#####") +
                len("#####DET STATE FLUENTS AND CPFS#####"):
                file_str.find(
                    "#####PROB STATE FLUENTS AND CPFS#####")].strip().split(
            "## index\n")[1:]
        det_str = [i.strip().split('\n') for i in det_str]  # Deterministic state fluents
        prob_str = file_str[
                        file_str.find(
                            "#####PROB STATE FLUENTS AND CPFS#####") +
                        len("#####PROB STATE FLUENTS AND CPFS#####"):
                        file_str.find("#####REWARD#####")].strip().split(
            "## index\n")[1:]
        prob_str = [i.strip().split('\n') for i in prob_str]  # Probability Transitions
        
        # Construct the mapping from states to nums
        self.num_to_state = [None] * self.num_state_vars # Inverse mapping
        for var in det_str + prob_str:
            state_var = var[2].replace(' ', '')
            var_num = int(var[11])
            formula = var[9].strip()
            self.state_to_num[state_var] = var_num
            self.num_to_state[var_num] = state_var
            self.parse_formula(formula, state_var)

        # Getting reward formula
        reward_str = file_str[
                        file_str.find(
                            "#####REWARD#####\n## formula") +
                        len("#####REWARD#####\n## formula"):
                        file_str.find("## min\n")].strip()
        self.reward_formula = self.get_partial_formula(reward_str)

        self.reward_min = float(file_str[
                        file_str.find(
                            "## min\n") +
                        len("## min\n"):
                        file_str.find("## max\n")].strip())

        self.reward_max = float(file_str[
                        file_str.find(
                            "## max\n") +
                        len("## max\n"):
                        file_str.find("## independent from actions\n")].strip())


    def parse_domain_file(self, file_lines):  # Parse the domain file
        for line in file_lines:  # For all lines in the domain definition file
            line = line.strip()
            line = line[:line.find('//')].strip()
            if 'object' in line:  # Append possible objects in a list
                self.domain_object_types.append(line[:line.find(':')].strip())
            elif '-fluent' in line:
                values = line[line.find('{') + 1:line.find('}')].split(',')  # Characteristics of the non-fluent
                name = line[:line.find(':')].strip()  # Name of the non-fluent (CONNECTED, REBOOT PROB)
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
                parameters = None
                if name.count('(') > 0:
                    parameters = name[name.find('(') + 1:name.find(')')].strip().replace(' ', '')
                    name = name[:name.find('(')].strip()
                if 'action-fluent' in line:
                    self.action_fluents.append((name, type_val, default, parameters))
                elif 'state-fluent' in line: 
                    self.state_fluents.append((name, type_val, default, parameters))
                else:
                    self.non_fluents.append((name, type_val, default, parameters))
        file_str = functools.reduce(lambda a, b: a + b, file_lines) # Combines lines
        cpfs_index = file_str.find("cpfs")
        cpfs_end = file_str[cpfs_index:].find("};") + cpfs_index
        self.cpfs_str = file_str[cpfs_index:cpfs_end]
        precond_index = file_str.find("state-action-constraints")
        if precond_index >= 0:
            precond_end = file_str[precond_index:].find("};") + precond_index
            self.precond_str = file_str[precond_index:precond_end]
            reward_index = precond_end
        else:
            self.precond_str = ""
            reward_index = cpfs_end
        reward_index += file_str[reward_index:].find("reward = ")
        reward_end = file_str[reward_index:].find(";") + reward_index
        self.reward_str = file_str[reward_index:reward_end]
        del file_str

    def parse_instance_file(self, file_str):
        for ob_type in self.domain_object_types:  # Object types (Computer in sysadmin)
            c = re.findall('{0} : {{.*?}}'.format(ob_type), file_str)[0]
            temp = c[c.find("{") + 1:c.find("}")].split(',')
            temp = [i.strip() for i in temp]  # Find all objects of that type
            for ob_name in temp:  # Add them to this dict
                self.object_name_to_type[ob_name] = ob_type

        for nf, val_type, default, params in sorted(self.non_fluents):
            if params is None:
                if val_type is bool:
                    # boolean unpara
                    pr = re.findall("{}'?;".format(nf), file_str)
                    if len(pr) > 0:
                        self.non_fluent_values[nf] = 0 if "'" in pr[0] else 1
                else:
                    # numeric unpara
                    pr = re.findall('{} = [-+]?[0-9]*\.?[0-9]+;'.format(nf), file_str)
                    if len(pr) > 0:
                        self.non_fluent_values[nf] = float(pr[0].split()[-1].strip(";"))
            else:
                values = []
                if val_type is bool:
                    # boolean para
                    pr = re.findall("{}\(.*?\)'?;".format(nf), file_str)
                    for c in pr:
                        args = c[c.find("(") + 1:c.find(")")].replace(" ", "")
                        values.append((args, 0 if "'" in pr[0] else 1))
                else:
                    # numeric para
                    pr = re.findall('{}\(.*?\) = [-+]?[0-9]*\.?[0-9]+;'.format(nf), file_str)
                    for c in pr:
                        args = c[c.find("(") + 1:c.find(")")].replace(" ", "")
                        values.append((args, float(c.split()[-1].strip(";"))))
                if len(values) > 0:
                    self.non_fluent_values[nf] = values

    def get_attr(self, attr):
        if attr not in self.__dict__.keys():
            raise KeyError("Wrong attr")
        return self.__dict__[attr]

    def get_termination_var_num(self):
        if "terminated" in self.state_to_num:
            termination_id = self.state_to_num["terminated"]
            print("Termination var: ", termination_id)
            return termination_id
        else:
            return -1

    def parse_formula(self, formula, state_var):
        var_num = self.state_to_num[state_var]
        self.formulae_str[state_var] = formula
        self.formulae[var_num] = self.get_partial_formula(formula)

    def find_dependencies(self, state_var):
        formula = self.formulae_str[state_var]
        if 'switch' in formula:
            formula = formula[7:-1].strip()
        brackets = []
        i = 0
        j = 0
        while (i < len(formula)):
            j = i
            if formula[i] == '(':
                count = 0
                while (j < len(formula)):
                    if (formula[j] == '('):
                        count += 1
                    elif formula[j] == ')':
                        count -= 1
                    if count == 0:
                        break
                    j += 1
                if formula[j] == ')':
                    brackets.append(formula[i:j + 1])
                i = j + 1
            else:
                i += 1
        return [re.findall('\$a\(\d+\).*?\$s\(\d+\)', bac) for bac in brackets if '$c(0)' not in bac]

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
                        stack.append(partial(self.act, o1))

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
        actions = [0] * self.num_actions
        actions[action] = 1
        reward = self.reward_formula(state, actions)
        for (i, node) in enumerate(state):
            next_state[i] = self.formulae[i](state, actions)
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
