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
        # DBN instance
        if os.path.isfile(self.dot_file):
            with open(self.dot_file) as f:
                self.dot_instance_file_str = f.read()
        else:
            raise ValueError(f"File {self.dot_file} doesn't exist. Run './prepare_instance.py {domain} {instance}' first.")

        # OT: object tuple
        self.sf_connections = set()  # contains tuple of (state object,state object) connections in objects
        self.af_connections = set()  # contains tuple of (state object,action object) connections in objects
        self.parse_dot_file()

        self.sf_node_names = set(self.node_state_fluents.keys())  # contains name of nodes(states) from dbn
        self.af_node_names = set(self.node_action_fluents.keys()) # contains name of nodes(actions) from dbn
        self.nf_node_names = set()
        for v in self.nf_values.values():
            for (args, _) in v:
                self.nf_node_names.add(','.join(args))
        self.ot_names = set(self.object_types.keys()) | self.sf_node_names | self.af_node_names | self.nf_node_names
        
        # Added by Vishal
        self.ot_types = set(self.type_names)
        for ot_name in self.ot_names:  
            # Types of nodes in graph
            # (Say an object is a computer and bird, and one object is computer - two types of nodes in the graph)
            objects = ot_name.split(',')
            types = [self.object_types[o] for o in objects]
            self.ot_types.add(','.join(types))

        self.max_arity = max([len(f[3]) for f in self.sf_info + self.nf_info])
        self.node_dict = {}  # Node in the dbn to index dict
        self.extended_node_dict = {}  # Extended node_dict
        self.build_graph()

        # Node type encoding
        self.type_encoding = []
        for i in range(len(self.node_dict)):
            self.type_encoding.append([0 for _ in range(len(self.ot_types))])
        for node_key, node_index in self.node_dict.items():
            objects = ot_name.split(',')
            types = [self.object_types[o] for o in objects]
            node_type = ','.join(types)
            for t, type_key in enumerate(sorted(self.ot_types)):
                if type_key == node_type:
                    self.type_encoding[node_index][t] = 1
                else:
                    self.type_encoding[node_index][t] = 0

    def parse_dot_file(self):  # Parse graph visualization dot files
        # parameters from dbn
        self.color = {  # Refer to the paper for an example of a dbn
            'initial_state': 'lightblue',  # Initial State visualized in this color in dbn
            'final_state': 'gold1',  # Final State Visualized in this color in the dbn
            'action': 'olivedrab1'  # Action visualized in this color in the dbn
        }
        action_fluent_num = { a[0]: i for i, a in enumerate(self.af_info) }

        file_str = self.dot_instance_file_str.strip().split(';')
        self.node_state_fluents = {}  # contains state-fluent names for an object (param)
        self.node_action_fluents = {}  # contains action template for an object
        for k, line in enumerate(file_str):  # For all lines in file_str
            if self.color['final_state'] in line:  # Identify line as defining final state
                c = re.findall('\".*?\"', line)[0][1:-1]
                if '$' in c:
                    obj = c[c.find('$'):c.find(')')].replace('$','').replace(' ','')  # Object associated with that node (c1,c2 in sysadmin) ((x1,x2) in navigation)
                    state_fluent = c[:c.find('\'')].replace('$','')  # The predicate variable (running in sysadmin, robot-at in navigation)
                    if obj not in self.node_state_fluents:
                        # Set state of say c3 to running (sysadmin)
                        self.node_state_fluents[obj] = set({state_fluent}) 
                    else:
                        # Add all possible variables over c3 (running, on, off)
                        self.node_state_fluents[obj].add(state_fluent)  
            elif self.color['action'] in line:  # Identify line as defining an action
                c = line[:line.find('[color')].strip().replace('\"', '')
                if '$' in c:
                     # Variable over which action is parametrized (c2 in sysadmin)
                    obj = c[c.find('$'):c.find(')')].replace('$', '').replace(' ','') 
                    action_fluent = c[:c.find('(')].replace('$', '')  # Action var (reboot in sysadmin)
                    self.action_fluent_params[action_fluent] = obj
                    if obj not in self.node_action_fluents:
                        self.node_action_fluents[obj] = set({action_fluent})  # Set action of say c3 to reboot
                    else:
                        self.node_action_fluents[obj].add(action_fluent)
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

                if from_fluent not in action_fluent_num: # State fluent
                    if from_obj == "": # No parameter
                        continue # Unparameterized state fluent (no connection)
                    # Add connection between two nodes
                    self.sf_connections.add((from_obj, to_obj)) 
                elif from_obj == "":  # Unparameterized action fluent
                    # Add connection between action and node
                    self.af_connections.add((None, to_obj, action_fluent_num[from_fluent]))
                else: # Parameterized action fluent
                    # Add connection between the action+node to node
                    self.af_connections.add((from_obj, to_obj, action_fluent_num[from_fluent]))  

    def build_graph(self):
        # 1. Create nodes of the instance graph
        for k, obj in enumerate(sorted(self.sf_node_names)):
            self.node_dict[obj] = k
            self.extended_node_dict[obj] = k
        for k, obj in enumerate(sorted(self.af_node_names - self.sf_node_names)):
            self.extended_node_dict[obj] = k + len(self.sf_node_names)
        
        # Vishal Start: Add new Nodes for non-fluents and gnd objects
        offset = len(self.node_dict)
        k = 0
        for obj in self.ot_names:
            if obj not in self.node_dict:
                self.node_dict[obj] = k + offset
                k += 1
        for obj in sorted(self.ot_types):
            if obj not in self.node_dict:
                self.node_dict[obj] = k + offset
                k += 1

        print(self.node_dict.keys())

        self.node_nf_features = [[] for _ in self.node_dict.keys()]
        self.graph_nf_features = []
        for nf, _, default, param_types in self.nf_info:
            if len(param_types) == 0:
                self.graph_nf_features.append(default)
                continue
            ot_type = ','.join(param_types)
            if ot_type not in self.ot_types:
                print("Parse_instance.build_graph: Should not happen: all keys should be there")
                exit(-1)
            for i in self.node_dict.values():  # Add this non-fluent to each objects nf values (Boolean nf so for all objects)
                self.node_nf_features[i].append(default)
            for (node, value) in self.nf_values[nf]:
                i = self.node_dict[",".join(node)]
                self.node_nf_features[i][-1] = value
        self.num_nf_features = len(self.nf_info) - len(self.graph_nf_features)

        unpara_sf = [sf[0] for sf in self.sf_info if len(sf[3]) == 0]
        self.graph_sf_feature_vars = [self.var_to_num[sf] for sf in unpara_sf]

        para_sf = [sf[0] for sf in self.sf_info if len(sf[3]) > 0]
        self.node_sf_feature_vars = [None] * len(self.node_dict)
        # for ot, item in self.node_nf_features.items():
        for ot, i in self.node_dict.items():
            # State-fluents
            self.node_sf_feature_vars[i] = [-1] * len(para_sf)
            for f, sf in enumerate(para_sf):
                var = sf + "(" + ot + ")"
                if var in self.var_to_num:
                    self.node_sf_feature_vars[i][f] = self.var_to_num[var]
        self.num_sf_features = len(para_sf)

        # Action
        self.templates_with_effects = set()
        self.action_effect_nodes = {}
        if not self.remove_dbn:
            for arg, node, template_num in sorted(self.af_connections):  # ToObj, FromObj, FromVar
                if arg is None: continue
                action_template = self.af_info[template_num][0]
                ground_action = action_template + '(' + arg + ')'
                try:
                    action_num = self.action_to_num[ground_action]
                except KeyError as e:
                    print("Ground action not found: " + ground_action) 
                    continue
                if action_num not in self.action_effect_nodes:
                    self.templates_with_effects.add(template_num)
                    self.action_effect_nodes[action_num] = set()
                node_num = self.node_dict[node]
                self.action_effect_nodes[action_num].add(node_num)
            for k, v in list(self.action_effect_nodes.items()):
                self.action_effect_nodes[k] = tuple(v)
            self.action_effect_nodes[0] = tuple()
        self.action_arg_nodes = [[self.node_dict[o] for o in a[2]] for a in self.action_info]

        # Building adjacency lists
        self.build_adjacency_lists()

        self.extended_detailed_action = {}
        for action_num, (action, template_num, params) in enumerate(self.action_info):
            if len(params) == 0:  # Unpara action
                self.extended_detailed_action[action_num] = (template_num, -1, -1)  # Unpara actions
                continue
            ot = ','.join(params)
            node = -1
            if ot in self.node_dict:
                node = self.node_dict[ot]
            self.extended_detailed_action[action_num] = (
                template_num, 
                self.extended_node_dict[ot],
                node
            )
        self.extended_detailed_action[0] = (0, -1, -1)
        
        print("Graph built")

    def build_adjacency_lists(self):
        extra_adj = 1
        if self.add_separate_adj:
            # Last 2 are extra layers. -2 is for DBN edges and -1 for (x,y) to x and y each
            extra_adj += 2
        if self.add_edge_type:
            extra_adj += self.max_arity
        self.adjacency_lists = [{} for _ in range(self.get_num_action_templates() + extra_adj)]  # the kth adjacency list defines adjacency due to kth action template (Into different decoders?)
        if not self.remove_dbn:
            for start, end in sorted(self.sf_connections):
                if self.node_dict[start] not in self.adjacency_lists[0].keys():  # Add directed edges to the
                    self.adjacency_lists[0][self.node_dict[start]] = [self.node_dict[end]]
                else:
                    self.adjacency_lists[0][self.node_dict[start]].append(self.node_dict[end])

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

        for var, _, params, formula in self.var_info:
            if len(params) == 0:
                continue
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
            dependencies = [re.findall('\$a\(\d+\).*?\$s\(\d+\)', bac) for bac in brackets if '$c(0)' not in bac]
            start = ",".join(params)
            start_num = self.node_dict[start]
            for ininin in dependencies:
                for dep in ininin:
                    try:
                        ac_num, var_num = tuple(map(int, re.findall('\d+', dep)))
                        ac_num += 1
                    except ValueError:
                        continue
                    if var_num in self.var_info:
                        end = ",".join(self.var_info[var_num][2])
                        end_num = self.node_dict[end]
                        template_num = self.action_info[ac_num][1]
                        if start_num not in self.adjacency_lists[template_num]:
                            self.adjacency_lists[template_num][start_num] = []
                        if end_num not in self.adjacency_lists[template_num][start_num]:
                            self.adjacency_lists[template_num][start_num].append(end_num)

        if self.split_dbn:
            # Split edge type layers
            dbn_edge_types = []
            for start, end in self.sf_connections:
                # Edge between two types of nodes
                start_type = tuple([self.ot_type[x] for x in start.split(",")])
                end_type = tuple([self.ot_type[x] for x in end.split(",")])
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
            for start, end in self.sf_connections:
                # Add a type edge for each node edge with this type
                start_type = tuple([self.ot_type[x] for x in start.split(",")])
                end_type = tuple([self.ot_type[x] for x in end.split(",")])
                idx = self.dbn_edge_types_to_idx[(start_type, end_type)]
                self.adjacency_lists[offset+idx][self.node_dict[start]].append(self.node_dict[end])

        # Add adjacency lists of object nodes
        for i in range(1, self.get_num_action_templates() + 1):
            self.extended_adjacency_lists[i] = {k: [] for k in range(len(self.ot_names))}
        for i in range(len(self.ot_names)):
            if i not in self.extended_adjacency_lists[0].keys():
                self.extended_adjacency_lists[0][i] = []


        for arg, node, template_num in sorted(self.af_connections):
            if arg is None: continue
            ext_node = self.extended_node_dict[node]
            ext_arg = self.extended_node_dict[arg]
            template_adj_list = self.extended_adjacency_lists[template_num]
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
        return len(self.af_info)

    def get_num_adjacency_lists(self):
        return len(self.adjacency_lists)

    # Net Input

    def get_node_features(self, state: tuple) -> list:  # Given a vector of the state, build feature vector for each fluents
        # For all fluents for all possible nodes in the dbn
        f_features = [[0] * self.num_sf_features for _ in range(len(self.node_dict))]  
        for node_num, feature_vars in enumerate(self.node_sf_feature_vars):  # For each parameter of the fluent (a vertex in the graph - remember dbn)
            for feature_num, var_num in enumerate(feature_vars): 
                if var_num < 0: continue
                f_features[node_num][feature_num] = float(state[var_num])
        return f_features

    def get_graph_features(self, state: tuple):
        gf = [state[i] for i in self.graph_sf_feature_vars]
        gf.append(self.horizon)
        return gf

    def get_action_nodes(self, action_num):
        template_num = self.action_info[action_num][1] # Name of lifted action
        arg_nodes = self.action_arg_nodes[action_num] # Parameter nodes
        if template_num in self.templates_with_effects:
            if action_num in self.action_effect_nodes:
                eff_nodes = self.action_effect_nodes[action_num] # Effect nodes
            else:
                eff_nodes = self.action_effect_nodes[0] # empty tuple
        else:
            eff_nodes = None
        return template_num, arg_nodes, eff_nodes

    def get_embedding_repr(self, embeddings):  # Assuming a single embedding (batch_size = 1)
        embeddings = np.array(embeddings)
        embeddings = np.around(embeddings, decimals=2)[0]
        toReturn = ""
        for node in sorted(self.sf_node_names):
            toReturn += node + " " + str(list(embeddings[self.node_dict[node]])) + "\n"
        return toReturn
