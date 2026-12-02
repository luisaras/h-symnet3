import copy
import os, pdb
import re
import numpy as np
import sys
import functools
import json
from functools import partial
from copy import deepcopy
from tabulate import tabulate

from multi_train.rddl import InstanceParser 

class InstanceGraph(InstanceParser):
    def __init__(self, domain="navigation", instance="1", benchmark_folder="",
                add_separate_adj = False, add_edge_type = True, use_only_first_adj = False,
                remove_dbn = False, merged_model = True, split_dbn = False):
        super().__init__(domain, instance, benchmark_folder)
        self.add_separate_adj = add_separate_adj # Keep DBN edges separately in two extra adjacency layers
        self.add_edge_type = add_edge_type # An extra adjacency layer for each edge type
        self.use_only_first_adj = use_only_first_adj # Unused (?)
        self.remove_dbn = remove_dbn # Discard DBN layers
        self.merged_model = merged_model # Add new edges between new nodes for non-fluents and gnd objects
        self.split_dbn = split_dbn # Add layer of type edges (one layer for each type pair of connected nodes)
        
        self.dot_file = os.path.join(self.domain_folder, "dbn", self.domain + "_inst_mdp__" + self.instance + ".dot")
        # DBN
        if os.path.isfile(self.dot_file):
            with open(self.dot_file) as f:
                dot_instance_file_str = f.read()
        else:
            raise ValueError(f"File {self.dot_file} doesn't exist. Run './prepare_instance.sh {self.domain} {self.instance}' first.")

        self.object_names = set()  # contains name of nodes from dbn
        self.para_state_names = set()  # contains name of state templates
        self.para_action_names = set()  # contains name of action templates
        self.state_object_names = set()  # contains name of nodes(states) from dbn
        self.para_state_of_objects = {}  # contains fluent state template for an object
        self.action_object_names = set()  # contains name of nodes(actions) from dbn
        self.para_action_of_objects = {}  # contains action template for an object
        self.para_state_connections = set()  # contains tuple of (state object,state object) connections in objects
        self.para_action_connections = set()  # contains tuple of (state object,action object) connections in objects
        self.unpara_action_connections = set()
        self.unpara_state_names = set()  # contains name of state templates (unparameterized)
        self.unpara_action_names = set()  # contains name of action templates (unparameterized)
        self.parse_dot_file(dot_instance_file_str)
        
        # Vishal Start: To count max arity of any non-fluent
        self.max_arity = 0
        for fluent in self.non_fluents + self.state_fluents:
            if fluent[-1] is None: continue
            arity = fluent[-1].count(",") + 1
            if self.max_arity < arity:
                self.max_arity = arity
        # Vishal End

        self.unpara_vars = set() # contains the name of unparameterised state variables
        self.build_graph()

        # Node type encoding
        self.type_encoding = []
        for i in range(len(self.node_dict)):
            self.type_encoding.append([0 for _ in range(len(self.type_of_nodes_in_graph))])
        for node_key, node_index in self.node_dict.items():
            names = node_key.split(",") # Split objects
            node_type = ",".join([self.object_name_to_type[n] for n in names]) # Merge object types
            for type_key, t in enumerate(sorted(self.type_of_nodes_in_graph)):
                if t == node_type:
                    self.type_encoding[node_index][type_key] = 1
                else:
                    self.type_encoding[node_index][type_key] = 0

    def parse_dot_file(self, dot_instance_file_str):  # Parse graph visualization dot files
        # parameters from dbn
        color = {  # Refer to the paper for an example of a dbn
            'initial_state': 'lightblue',  # Initial State visualized in this color in dbn
            'final_state': 'gold1',  # Final State Visualized in this color in the dbn
            'action': 'olivedrab1'  # Action visualized in this color in the dbn
        }

        file_str = dot_instance_file_str.strip().split(';')
        for k, line in enumerate(file_str):  # For all lines in file_str
            if color['final_state'] in line:  # Identify line as defining final state
                c = re.findall('\".*?\"', line)[0][1:-1]
                if '$' in c:
                    obj = c[c.find('$'):c.find(')')].replace('$','').replace(' ','')  # Object associated with that node (c1,c2 in sysadmin) ((x1,x2) in navigation)
                    state_var = c[:c.find('\'')].replace('$','')  # The predicate variable (running in sysadmin, robot-at in navigation)
                    self.object_names.add(obj)
                    self.para_state_names.add(state_var)
                    if obj not in self.para_state_of_objects:
                        self.para_state_of_objects[obj] = set({state_var})  # Set state of say c3 to running (sysadmin)
                    else:
                        self.para_state_of_objects[obj].add(
                            state_var)  # Add all possible variables over c3 (running, on, off)
                else:
                    self.unpara_state_names.add(c.replace('\'', ''))  # Unparametrized state variables (Which domains?)
            elif color['action'] in line:  # Identify line as defining an action
                c = line[:line.find('[color')].strip().replace('\"', '')
                if '$' in c:
                    obj = c[c.find('$'):c.find(')')].replace('$', '').replace(' ','')  # Variable over which action is parametrized (c2 in sysadmin)
                    action_var = c[:c.find('(')].replace('$', '')  # Action var (reboot in sysadmin)
                    self.object_names.add(obj)
                    self.para_action_names.add(action_var)
                    if obj not in self.para_action_of_objects:
                        self.para_action_of_objects[obj] = set({action_var})  # Set action of say c3 to reboot
                    else:
                        self.para_action_of_objects[obj].add(action_var)
                else:
                    self.unpara_action_names.add(c.replace('$', ''))  # Unparametrized Action variables (For instance a reset action which resets the whole instance)
            elif '->' in line:  # Defines a edge in the DBN (In the bipartite graph)
                # "fluent(arg)" -> "fluent(arg)"
                sp = line.split('->')
                f = sp[0].strip().replace('$','')
                t = sp[1].strip().replace('$','')

                # State of the node from which edge starts (running)
                from_fluent = f[f.find('\"')+1:f.find('(')]

                from_obj = ""
                if f.find('(') != -1:
                    # Parameters from which edge starts (c1)
                    from_obj = f[f.find('(')+1:f.find(')')].replace(' ','')  

                #to_var = t[t.find('\"') + 1:t.find('(')].replace('$', '').replace('\'', '')
                to_obj = ""
                if t.find('(') != -1:
                    to_obj = t[t.find('(')+1:t.find(')')].replace(' ', '')
                else:
                    continue # No nodes involved

                if from_obj == "": # No parameter
                    if from_fluent in self.unpara_action_names: # Unparameterized action fluent
                        # Add connection between action and node
                        self.unpara_action_connections.add((from_fluent, to_obj))
                    continue # Unparameterized state fluent
                elif from_fluent in self.para_state_names: # Parameterized state fluent
                    # Add connection between two nodes
                    self.para_state_connections.add((from_obj, to_obj)) 
                elif from_fluent in self.para_action_names: # Parameterized action fluent
                    # Add connection between the action+node to node
                    self.para_action_connections.add((to_obj, from_obj, from_fluent))  

        self.state_object_names = set(self.para_state_of_objects.keys())  # Obvious
        self.action_object_names = set(self.para_action_of_objects.keys())  # Obvious

    def build_graph(self):
        self.build_nodes()

        num_unpara_actions = len(self.unpara_action_names) + 1  # No-operation + unparametrized actions
        self.action_template_to_num = {}  # Action template to number mapping
        self.action_template_to_num["noop"] = 0
        for k, tp in enumerate(sorted(self.unpara_action_names)):
            self.action_template_to_num[tp] = k + 1
        for k, tp in enumerate(sorted(self.para_action_names)):
            self.action_template_to_num[tp] = k + num_unpara_actions

        self.action_templates = [0] * (self.num_actions + 1)
        self.action_arg_nodes = [[]] * (self.num_actions + 1)
        for action_num, action_name in enumerate(self.num_to_action):
            self.action_arg_nodes[action_num] = []
            if "(" in action_name:
                action_name = action_name.split("(")
                template_num = self.action_template_to_num[action_name[0]]
                self.action_templates[action_num] = template_num
                for o in action_name[1].split(")")[0].split(","):
                    self.action_arg_nodes[action_num].append(self.node_dict[o])
            else:
                self.action_templates[action_num] = self.action_template_to_num[action_name]

        # To see if any of the action of this type affects something
        #self.templates_with_effects = {self.action_template_to_num[i]:False for i in self.action_template_to_num.keys()}
        self.templates_with_effects = set()
        self.action_effect_nodes = {}
        if not self.remove_dbn:
            for node, arg, action_template in sorted(self.para_action_connections):  # ToObj, FromObj, FromVar
                try:
                    ground_action = action_template + '(' + arg + ')'
                    action_num = self.action_to_num[ground_action]
                except KeyError as e:
                    # Ground action not found
                    continue
                if action_num not in self.action_effect_nodes:
                    self.templates_with_effects.add(self.action_templates[action_num])
                    self.action_effect_nodes[action_num] = set()
                node_num = self.node_dict[node]
                self.action_effect_nodes[action_num].add(node_num)
            for k, v in list(self.action_effect_nodes.items()):
                self.action_effect_nodes[k] = tuple(v)
            self.action_effect_nodes[-1] = tuple()
        

        # Building adjacency lists
        self.build_adjacency_lists()

        self.extended_detailed_action = {}
        for k in sorted(self.action_to_num.keys()):
            if k.find('(') == -1:  # Unpara action
                self.extended_detailed_action[self.action_to_num[k]] = (
                    self.action_template_to_num[k], -1, -1)  # Unpara actions
                continue
            action_num = self.action_to_num[k]
            action_template = self.action_templates[action_num]
            action_obj = k.split('(')[1].split(')')[0]
            if action_obj in self.node_dict:
                self.extended_detailed_action[action_num] = (
                    action_template,
                    self.extended_node_dict[action_obj],
                    self.node_dict[action_obj])
            else:
                self.extended_detailed_action[action_num] = (
                    action_template,
                    self.extended_node_dict[action_obj], 
                    -1)
        
        self.fluent_feature_dims = len(self.para_state_names) + len(self.unpara_vars)
        self.graph_fluent_feature_dims = len(self.unpara_state_names)

        print("Graph built")


    def build_nodes(self):
        unary_non_fluents = []  # Non-fluents with one parameters
        multiary_non_fluents = []
        self.unpara_nf_values = []
        for nf in self.non_fluents:
            if nf[-1] is None:
                if nf[0] in self.non_fluent_values:
                    self.unpara_nf_values.append(self.non_fluent_values[nf[0]])
                else:
                    self.unpara_nf_values.append(nf[2]) # Default value
            elif "," in nf[-1]:
                multiary_non_fluents.append(nf)
            else:
                unary_non_fluents.append(nf)

        # Vishal Start
        self.type_of_nodes_in_graph = set(self.domain_object_types)  # types of state nodes
        for ob_name in self.object_names:  # Types of nodes in graph (Say an object is a computer and bird, and one object is computer - two types of nodes in the graph)
            temp = ob_name.split(',')
            temp = [self.object_name_to_type[i] for i in temp]
            self.type_of_nodes_in_graph.add(','.join(temp))
        for nf in multiary_non_fluents:
            self.type_of_nodes_in_graph.add(nf[-1])
        # Vishal End

        # 1. Create nodes of the instance graph
        self.node_dict = {}  # Node in the dbn to index dict
        self.extended_node_dict = {}  # Extended node_dict
        for k, obj in enumerate(sorted(self.state_object_names)):
            self.node_dict[obj] = k
            self.extended_node_dict[obj] = k
        for k, obj in enumerate(sorted(self.action_object_names - self.state_object_names)):
            self.extended_node_dict[obj] = k + len(self.state_object_names)
        self.fluent_nodes = list(range(len(self.node_dict)))
        
        # Vishal Start: Add new Nodes for non-fluents and gnd objects
        k = len(self.node_dict)
        for obj in sorted(set(self.object_name_to_type.keys())):
            if obj not in self.node_dict:
                self.node_dict[obj] = k
                k += 1
        for nf in multiary_non_fluents: # No need to add unary as individual objects
            if nf[-1] not in self.type_of_nodes_in_graph:
                continue            
            if nf[1] is not bool: # Only for boolean non-fluents (why?)
                continue
            if nf[0] in self.non_fluent_values:   
                for obj, value in self.non_fluent_values[nf[0]]:
                    if obj not in self.node_dict: # and value == 1?
                        self.node_dict[obj] = k
                        k += 1
        # Vishal End

        self.nf_features = [[] for _ in self.node_dict.keys()]  # NF Features for each node
        for nf in unary_non_fluents + multiary_non_fluents:  # For all unary non-fluents
            if "," in nf[-1]:
                if nf[-1] not in self.type_of_nodes_in_graph:
                    print("Parse_instance.build_graph: Should not happen: all keys should be there")
                    exit(-1)
            else: # unary
                temp_flag = False
                for key in self.type_of_nodes_in_graph:  # Non-fluent depends on an object which is present in the types of nodes (Always true??)
                    if nf[-1] in key:
                        temp_flag = True
                if not temp_flag:
                    continue
            for key, i in self.node_dict.items():  # Add this non-fluent to each objects nf values (Boolean nf so for all objects)
                self.nf_features[i].append(nf[2]) # Default
            if nf[0] in self.non_fluent_values:
                for node, value in self.non_fluent_values[nf[0]]:
                    i = self.node_dict[node]
                    self.nf_features[i][-1] = value

        self.fluent_state_dict = {}
        for i, sn in enumerate(sorted(self.para_state_names)):
            self.fluent_state_dict[sn] = i  # State to index

    def build_adjacency_lists(self):
        extra_adj = 1
        if self.add_separate_adj:
            # Last 2 are extra layers. -2 is for DBN edges and -1 for (x,y) to x and y each
            extra_adj += 2
        if self.add_edge_type:
            extra_adj += self.max_arity
        self.adjacency_lists = [{} for _ in range(self.get_num_action_templates() + extra_adj)]  # the kth adjacency list defines adjacency due to kth action template (Into different decoders?)
        self.num_nodes = len(self.node_dict)
        if not self.remove_dbn:
            for a, b in sorted(self.para_state_connections):
                if self.node_dict[a] not in self.adjacency_lists[0].keys():  # Add directed edges to the
                    self.adjacency_lists[0][self.node_dict[a]] = [self.node_dict[b]]
                else:
                    self.adjacency_lists[0][self.node_dict[a]].append(self.node_dict[b])

        # Keep DBN edges separately in -2 adj
        if self.add_separate_adj:
            for k in self.adjacency_lists[0].keys():
                self.adjacency_lists[-2][k] = self.adjacency_lists[0][k]

        # Vishal Start: Add new edges between new nodes for non-fluents and gnd objects
        if self.merged_model:
            for k, obj in enumerate(sorted(self.node_dict.keys())):
                for next_obj in obj.split(","):
                    if self.node_dict[obj] not in self.adjacency_lists[0]:
                        self.adjacency_lists[0][self.node_dict[obj]] = []

                    # if self.node_dict[next_obj] not in self.adjacency_lists[0]:
                    # 	self.adjacency_lists[0][self.node_dict[next_obj]] = [self.node_dict[obj]]
        else:
            for k, obj in enumerate(sorted(self.node_dict.keys())):
                for next_obj in obj.split(","):
                    if self.node_dict[obj] not in self.adjacency_lists[0]:
                        self.adjacency_lists[0][self.node_dict[obj]] = [self.node_dict[next_obj]]
                        # if self.add_separate_adj:
                        # 	self.adjacency_lists[-2][self.node_dict[obj]] = []
                    else:
                        if self.node_dict[next_obj] not in self.adjacency_lists[0][self.node_dict[obj]]:
                            self.adjacency_lists[0][self.node_dict[obj]].append(self.node_dict[next_obj])

                    if self.node_dict[next_obj] not in self.adjacency_lists[0]:
                        self.adjacency_lists[0][self.node_dict[next_obj]] = [self.node_dict[obj]]
                        # if self.add_separate_adj:
                        # 	self.adjacency_lists[-2][self.node_dict[obj]] = []
                    else:
                        if self.node_dict[obj] not in self.adjacency_lists[0][self.node_dict[next_obj]]:
                            self.adjacency_lists[0][self.node_dict[next_obj]].append(self.node_dict[obj])

        # For the case where we want to add edge types
        if self.add_edge_type:
            offset = len(self.adjacency_lists) - self.max_arity
            # Copy keys
            for zz in range(offset, len(self.adjacency_lists)):
                self.adjacency_lists[zz] = {k: [] for k in self.adjacency_lists[0].keys()}


            for k, obj in enumerate(sorted(self.node_dict.keys())):
                splits = obj.split(",")
                for zz in range(len(splits)):
                    next_obj = splits[zz]
                    if self.node_dict[obj] not in self.adjacency_lists[offset+zz]:
                        self.adjacency_lists[offset+zz][self.node_dict[obj]] = [self.node_dict[next_obj]]
                    else:
                        if self.node_dict[next_obj] not in self.adjacency_lists[offset+zz][self.node_dict[obj]]:
                            self.adjacency_lists[offset+zz][self.node_dict[obj]].append(self.node_dict[next_obj])

                    if self.node_dict[next_obj] not in self.adjacency_lists[offset+zz]:
                        self.adjacency_lists[offset+zz][self.node_dict[next_obj]] = [self.node_dict[obj]]
                    else:
                        if self.node_dict[obj] not in self.adjacency_lists[offset+zz][self.node_dict[next_obj]]:
                            self.adjacency_lists[offset+zz][self.node_dict[next_obj]].append(self.node_dict[obj])

                    
        if self.add_separate_adj:
            for k in self.adjacency_lists[0].keys():
                if k not in self.adjacency_lists[-2]:
                    self.adjacency_lists[-2][k] = []

        # Exact same loop as above but for last adj i.e. for (x,) to x and y each.
        if self.add_separate_adj:
            for k, obj in enumerate(sorted(self.node_dict.keys())):
                for next_obj in obj.split(","):
                    if self.node_dict[obj] not in self.adjacency_lists[-1]:
                        self.adjacency_lists[-1][self.node_dict[obj]] = [self.node_dict[next_obj]]
                    else:
                        if self.node_dict[next_obj] not in self.adjacency_lists[-1][self.node_dict[obj]]:
                            self.adjacency_lists[-1][self.node_dict[obj]].append(self.node_dict[next_obj])

                    if self.node_dict[next_obj] not in self.adjacency_lists[-1]:
                        self.adjacency_lists[-1][self.node_dict[next_obj]] = [self.node_dict[obj]]
                    else:
                        if self.node_dict[obj] not in self.adjacency_lists[-1][self.node_dict[next_obj]]:
                            self.adjacency_lists[-1][self.node_dict[next_obj]].append(self.node_dict[obj])


        for i in range(1, self.get_num_action_templates() + 1):
            self.adjacency_lists[i] = {k: [] for k in self.adjacency_lists[0].keys()}

        self.extended_adjacency_lists = deepcopy(self.adjacency_lists)
        for state_var in self.num_to_state:
            dependencies = self.find_dependencies(state_var)
            for bracket in dependencies:
                for dep in bracket:
                    try:
                        ac_num, st_num = tuple(map(int, re.findall('\d+', dep)))
                    except ValueError:
                        continue
                    ac = self.num_to_action[ac_num].replace(' ', '')
                    st = self.num_to_state[st_num].replace(' ', '')
                    template_name = self.action_template_to_num[ac.split('(')[0]]
                    try:
                        node_name2 = re.findall('\(.*?\)', st)[0][1:-1]
                    except IndexError:
                        # No nodes found in this dependency
                        continue
                    if '(' in state_var:
                        node_name = state_var.split('(')[-1].replace('(', '').replace(')', '')
                    else:
                        self.unpara_vars.add(state_var)
                        continue
                    if self.node_dict[node_name] not in self.adjacency_lists[template_name]:
                        self.adjacency_lists[template_name][self.node_dict[node_name]] = [self.node_dict[node_name2]]
                    else:
                        if self.node_dict[node_name2] not in self.adjacency_lists[template_name][
                            self.node_dict[node_name]]:
                            self.adjacency_lists[template_name][self.node_dict[node_name]].append(
                                self.node_dict[node_name2])

        if self.split_dbn:
            # Split edge type layers
            dbn_edge_types = []
            for (start, end) in self.para_state_connections:
                # Edge between two types of nodes
                start_type = tuple([self.object_name_to_type[x] for x in start.split(",")])
                end_type = tuple([self.object_name_to_type[x] for x in end.split(",")])
                if (start_type, end_type) not in dbn_edge_types:
                    dbn_edge_types.append((start_type, end_type))
            dbn_edge_types = sorted(dbn_edge_types)
            # Dict of edge types to index
            self.dbn_edge_types_to_idx = {}
            for i, x in enumerate(dbn_edge_types):
                self.dbn_edge_types_to_idx[x] = i
            print("DBN Edge types:", self.dbn_edge_types_to_idx)    
            # Add new layer for each type
            offset = len(self.adjacency_lists)
            for _ in range(len(self.dbn_edge_types_to_idx)):
                self.adjacency_lists.append({k: [] for k in self.adjacency_lists[0].keys()})
            for (start, end) in self.para_state_connections:
                # Add a type edge for each node edge with this type
                start_type = tuple([self.object_name_to_type[x] for x in start.split(",")])
                end_type = tuple([self.object_name_to_type[x] for x in end.split(",")])
                idx = self.dbn_edge_types_to_idx[(start_type, end_type)]
                self.adjacency_lists[offset+idx][self.node_dict[start]].append(self.node_dict[end])

        # Add adjacency lists of object nodes
        for i in range(1, self.get_num_action_templates() + 1):
            self.extended_adjacency_lists[i] = {k: [] for k in range(len(self.object_names))}
        for i in range(len(self.object_names)):
            if i not in self.extended_adjacency_lists[0].keys():
                self.extended_adjacency_lists[0][i] = []


        for node, arg, action_template in sorted(self.para_action_connections):
            ext_node = self.extended_node_dict[node]
            ext_arg = self.extended_node_dict[arg]
            template_adj_list = self.extended_adjacency_lists[self.action_template_to_num[action_template]]
            # Edge from arg to node
            if ext_arg not in template_adj_list.keys():
                template_adj_list[ext_arg] = [ext_node]
            else:
                template_adj_list[ext_arg].append(ext_node)

        if not self.merged_model:
            if self.remove_dbn and self.add_edge_type:
                # Remove edge type layers
                self.adjacency_lists = self.adjacency_lists[-self.max_arity:]
            elif self.use_only_first_adj:
                self.adjacency_lists = [self.adjacency_lists[0]]

    # Net Params

    def get_num_edge_types(self):
        if self.split_dbn:
            return len(self.dbn_edge_types_to_idx)
        else:
            return None

    def get_num_action_templates(self):
        return len(self.action_template_to_num)

    def get_num_adjacency_list(self):
        return len(self.adjacency_lists)

    # Net Input

    def get_fluent_features(self, state: tuple) -> list:  # Given a vector of the state, build feature vector for each fluents
        # For all fluents for all possible nodes in the dbn
        f_features = [[0] * self.fluent_feature_dims for _ in range(len(self.node_dict))]  

        if len(self.unpara_vars) != 0:
            for i, st in enumerate(sorted(self.unpara_vars)):
                var_num = self.state_to_num[st]
                value = state[var_num]
                for row in f_features:
                    row[-i - 1] = value

        for st in self.para_state_names:  # For each fluent
            for node in self.state_object_names:  # For each parameter of the fluent (a vertex in the graph - rememberd dbn)
                node_index = self.node_dict[node]
                fluent_index = self.fluent_state_dict[st]
                try:  # Assign features from the mapping of nodes and states to indices
                    var_num = self.state_to_num[st + '(' + node + ')']
                    value = float(state[var_num])
                except KeyError as e:
                    value = 0
                f_features[node_index][fluent_index] = value

        return f_features

    def get_graph_fluent_features(self, state: tuple):
        gf = [0] * self.graph_fluent_feature_dims
        for i, key in enumerate(sorted(self.unpara_state_names)):
            if key in self.state_to_num:
                gf[i] = state[self.state_to_num[key]] # If unparametrized fluents , append it to the graph embedding
        gf.append(self.horizon)
        return gf

    def get_action_nodes(self, action_num):
        template_num = self.action_templates[action_num] # Name of lifted action
        arg_nodes = self.action_arg_nodes[action_num] # Parameter nodes
        if template_num in self.templates_with_effects:
            if action_num in self.action_effect_nodes:
                eff_nodes = self.action_effect_nodes[action_num] # Effect nodes
            else:
                eff_nodes = self.action_effect_nodes[-1] # empty tuple
        else:
            eff_nodes = None
        return template_num, arg_nodes, eff_nodes

    def get_embedding_repr(self, embeddings):  # Assuming a single embedding (batch_size = 1)
        embeddings = np.array(embeddings)
        embeddings = np.around(embeddings, decimals=2)[0]
        toReturn = ""
        for node in sorted(self.state_object_names):
            toReturn += node + " " + str(list(embeddings[self.node_dict[node]])) + "\n"
        return toReturn
