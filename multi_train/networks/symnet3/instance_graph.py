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

from multi_train.envs import InstanceParser 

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
        
        self.objects_in_instance_file_gnd = set(self.object_name_to_type.keys())
        self.build_graph()
        self.objects_in_instance_file_to_num_gnd = {i:self.node_dict[i] for i in sorted(self.objects_in_instance_file_gnd)}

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

    def build_graph(self):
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
        offset = len(self.node_dict)
        k = 0
        for obj in sorted(self.objects_in_instance_file_gnd):
            if obj not in self.node_dict:
                self.node_dict[obj] = k + offset
                k += 1
        # No need to add unary as individual objects
        offset = len(self.node_dict)
        k = 0
        for obj in sorted(self.multiple_nf_names_gnd):
            if obj not in self.node_dict:
                self.node_dict[obj] = k + offset
                k += 1

        for key in sorted(self.node_dict.keys()):
            self.para_state_of_objects_nf_values[key] = []
            self.para_state_of_objects_nf_values_names[key] = []
        for k, nf in enumerate(sorted(self.unary_nf_names)):  # For all unary non-fluents
            temp_flag = False
            for key in self.type_of_nodes_in_graph:  # Non-fluent depends on an object which is present in the types of nodes (Always true??)
                if nf[-1] in key:
                    temp_flag = True
            if not temp_flag:
                continue
            if nf[1] is bool:  # Only for boolean non-fluents
                pr = re.findall('{}\(.*?;'.format(nf[0]), self.instance_file_str)  # Check what object has this boolean non-fluent set to true

                for key in self.para_state_of_objects_nf_values.keys():  # Add this non-fluent to each objects nf values (Boolean nf so for all objects)
                    self.para_state_of_objects_nf_values[key].append(nf[2])
                for key in self.para_state_of_objects_nf_values_names.keys():
                    self.para_state_of_objects_nf_values_names[key].append(nf[0])

                for c in pr:
                    node = c[c.find("(") + 1:c.find(")")].replace(" ", "")
                    self.para_state_of_objects_nf_values[node][-1] = 1 - nf[2]  # Set it to true
            else:
                pr = re.findall('{}\(.*\) = [-+]?[0-9]*\.?[0-9]+'.format(nf[0]), self.instance_file_str)

                for key in self.para_state_of_objects_nf_values.keys():  # Add this non-fluent to each objects nf values (Boolean nf so for all objects)
                    self.para_state_of_objects_nf_values[key].append(nf[2])
                for key in self.para_state_of_objects_nf_values_names.keys():
                    self.para_state_of_objects_nf_values_names[key].append(nf[0])

                for c in pr:
                    node = c[c.find("(") + 1:c.find(")")].replace(" ", "")
                    self.para_state_of_objects_nf_values[node][-1] = float(c.split("=")[-1])

        for k, nf in enumerate(sorted(self.multiple_nf_names)):  # For all multiple non fluents (Repeat same thing as above)
            if nf[-1] not in self.type_of_nodes_in_graph:
                print("Parse_instance.build_graph: Should not happen: all keys should be there")
                exit(-1)
            if nf[1] is bool:
                pr = re.findall('{}\(.*?;'.format(nf[0]), self.instance_file_str)
                for key in self.para_state_of_objects_nf_values.keys():
                    self.para_state_of_objects_nf_values[key].append(nf[2])
                for key in self.para_state_of_objects_nf_values_names.keys():
                    self.para_state_of_objects_nf_values_names[key].append(nf[0])
                for c in pr:
                    node = c[c.find("(") + 1:c.find(")")].replace(" ", "")
                    self.para_state_of_objects_nf_values[node][-1] = 1 - nf[2]
            else:
                pr = re.findall('{}\(.*?;'.format(nf[0]), self.instance_file_str)
                for key in self.para_state_of_objects_nf_values.keys():
                    self.para_state_of_objects_nf_values[key].append(nf[2])
                for key in self.para_state_of_objects_nf_values_names.keys():
                    self.para_state_of_objects_nf_values_names[key].append(nf[0])
                for c in pr:
                    node = c[c.find("(") + 1:c.find(")")].replace(" ", "")
                    self.para_state_of_objects_nf_values[node][-1] = float(c.split("=")[-1].strip(";"))
        # Vishal End: Add non-fluent values again due to adding new nodes.


        self.num_graph_action = 1  # The no operation action (directly acts on the graph)
        self.num_parameter_actions = 0

        self.nf_features = [None] * len(self.node_dict)  # NF Features for each node
        # for key, item in self.para_state_of_objects_nf_values.items():
        for key, i in self.node_dict.items():
            self.nf_features[i] = self.para_state_of_objects_nf_values[key]  # Assign features for each node
        if len(self.nf_features) > 0 and self.nf_features[0] is not None:
            self.nonfluent_feature_dims = len(self.nf_features[0])
        else:
            self.nonfluent_feature_dims = 0
        self.graph_nonfluent_feature_dims = len(self.unpara_nf_values)

        self.fluent_state_dict = {}
        for i, sn in enumerate(sorted(self.para_state_names)):
            self.fluent_state_dict[sn] = i  # State to index

        self.num_graph_action = len(self.unpara_action_names) + 1  # No-operation + unparametrized actions
        self.action_template_to_num = {}  # Action template to number mapping
        for k, tp in enumerate(sorted(self.unpara_action_names)):
            self.action_template_to_num[tp] = k + 1
        for k, tp in enumerate(sorted(self.para_action_names)):
            self.action_template_to_num[tp] = k + self.num_graph_action

        self.num_to_action_template = {}
        for k, tp in enumerate(sorted(self.unpara_action_names)):
            self.num_to_action_template[k+1] = tp
        for k, tp in enumerate(sorted(self.para_action_names)):
            self.num_to_action_template[k+self.num_graph_action] = tp

        self.detailed_action = {}

        # To see if any of the action of this type affects something
        #self.action_affects = {self.action_template_to_num[i]:False for i in self.action_template_to_num.keys()}
        self.action_affects = {i: False for i in self.action_template_to_num.values()}
        
        for node, arg, action_template in sorted(self.para_action_connections):  # ToObj, FromObj, FromVar
            try:
                ground_action = action_template + '(' + arg + ')'
                action_num = self.action_to_num[ground_action]
            except KeyError as e:
                # Ground action not found
                continue
            template_num = self.action_template_to_num[action_template]
            node_num = self.node_dict[node]
            self.action_affects[template_num] = True
            if not self.remove_dbn:
                if action_num not in self.detailed_action.keys():
                    self.detailed_action[action_num] = (template_num, set([node_num]), [])  # Details about that action (Action_num, what template, which node it infolunces)
                else:
                    self.detailed_action[action_num][1].add(node_num)
            else:
                if action_num not in self.detailed_action.keys():
                    self.detailed_action[action_num] = (template_num, set(), [])

            if len(self.detailed_action[action_num][2]) == 0:
                for o in arg.split(","):
                    self.detailed_action[action_num][2].append(self.node_dict[o])
        self.detailed_action[0] = (0, set(), [])  # Unparameter action details
        for k in sorted(self.action_to_num.keys()):
            action_num = self.action_to_num[k]
            if action_num not in self.detailed_action.keys():  # This action doesnt influnce any node
                self.detailed_action[action_num] = (self.action_template_to_num[k.split("(")[0]], set(), [])
                if "(" in k:
                    for o in k.split("(")[1].split(")")[0].split(","):
                        self.detailed_action[action_num][2].append(self.node_dict[o])
                else:
                    self.detailed_action[action_num] = (self.action_template_to_num[k], set(), [])
        # Counting the number of types of actions
        self.num_types_action = -1
        for action_template, _, _ in self.detailed_action.values():
            self.num_types_action = max(self.num_types_action, action_template)
        self.num_types_action += 1

        # Building adjacency lists
        self.build_adjacency_lists()

        self.extended_detailed_action = {}
        for k in sorted(self.action_to_num.keys()):
            if k.find('(') == -1:  # Unpara action
                self.extended_detailed_action[self.action_to_num[k]] = (
                self.action_template_to_num[k], -1, -1)  # Unpara actions
                continue
            action_num = self.action_to_num[k]
            action_template = k.split('(')[0]
            action_obj = k.split('(')[1].split(')')[0]
            if action_obj in self.node_dict:
                self.extended_detailed_action[action_num] = (
                self.action_template_to_num[action_template], self.extended_node_dict[action_obj],
                self.node_dict[action_obj])
            else:
                self.extended_detailed_action[action_num] = (
                self.action_template_to_num[action_template], self.extended_node_dict[action_obj], -1)
        self.extended_detailed_action[0] = (0, -1)

        self.action_to_num['noop()'] = 0
        
        print("Graph built")

    def build_adjacency_lists(self):
        extra_adj = 1
        if self.add_separate_adj:
            # Last 2 are extra layers. -2 is for DBN edges and -1 for (x,y) to x and y each
            extra_adj += 2
        if self.add_edge_type:
            extra_adj += self.max_arity
        self.adjacency_lists = [{} for _ in range(len(
            self.action_template_to_num.keys()) + extra_adj)]  # the kth adjacency list defines adjacency due to kth action template (Into different decoders?)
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


        for i in range(1, len(self.action_template_to_num.keys()) + 1):
            self.adjacency_lists[i] = {k: [] for k in self.adjacency_lists[0].keys()}

        self.extended_adjacency_lists = deepcopy(self.adjacency_lists)
        for strrr in [self.det_str, self.prob_str]:  # For state fluents in deterministic and probablistic
            for ac in strrr:
                state_var = ac[2].replace(' ', '')
                state_var_ob = state_var.split('(')[-1].replace('(', '').replace(')', '')
                formula = ac[9].strip()

                # If switch is not in formula add brackets
                flag = 0
                self.parse_formula(formula, state_var, flag)
                if 'switch' in formula:
                    formula = formula[7:-1].strip()
                    flag = 1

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
                for ininin in dependencies:
                    for dep in ininin:
                        try:
                            ac_num, st_num = tuple(map(int, re.findall('\d+', dep)))
                        except ValueError:
                            continue
                        ac_num += 1
                        ac = self.num_to_action[ac_num].replace(' ', '')
                        st = self.num_to_state[st_num].replace(' ', '')
                        ac_temp = self.action_template_to_num[ac.split('(')[0]]
                        try:
                            st_ob = re.findall('\(.*?\)', st)[0][1:-1]
                        except IndexError:
                            continue
                        try:
                            if self.node_dict[state_var_ob] not in self.adjacency_lists[ac_temp]:
                                self.adjacency_lists[ac_temp][self.node_dict[state_var_ob]] = [self.node_dict[st_ob]]
                            else:
                                if self.node_dict[st_ob] not in self.adjacency_lists[ac_temp][
                                    self.node_dict[state_var_ob]]:
                                    self.adjacency_lists[ac_temp][self.node_dict[state_var_ob]].append(
                                        self.node_dict[st_ob])
                        except KeyError:
                            # Adding unparameterised state fluents
                            self.unpara_fluents.add(state_var_ob)
                            continue

        self.fluent_feature_dims = len(self.para_state_names) + len(self.unpara_fluents)
        self.graph_fluent_feature_dims = len(self.unpara_state_names)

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
        for i in range(1, len(self.action_template_to_num.keys()) + 1):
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

    def get_fluent_features(self, state: tuple) -> list:  # Given a vector of the state, build feature vector for each fluents
        # For all fluents for all possible nodes in the dbn
        f_features = [[0] * self.fluent_feature_dims for _ in range(len(self.node_dict))]  

        if len(self.unpara_fluents) != 0:
            for (i, st) in enumerate(sorted(self.unpara_fluents)):
                var_num = self.state_to_num[st]
                f_features[:, -i - 1] = state[var_num]

        for st in self.para_state_names:  # For each fluent
            for node in self.state_object_names:  # For each parameter of the fluent (a vertex in the graph - rememberd dbn)
                stn = st + '(' + node + ')'
                node_index = self.node_dict[node]
                fluent_index = self.fluent_state_dict[st]
                try:  # Assign features from the mapping of nodes and states to indices
                    var_index = self.state_to_num[stn]
                    value = float(state[var_index])
                except KeyError as e:
                    value = 0
                f_features[node_index][fluent_index] = value

        return f_features

    def get_graph_fluent_features(self, state: tuple):
        gf = []
        for key, i in self.state_to_num.items():
            if key in self.unpara_state_names:  # If unparametrized fluents , append it to the graph embedding
                gf.append(state[i])
        gf.append(self.horizon)
        return gf

    def get_embedding_repr(self, embeddings):  # Assuming a single embedding (batch_size = 1)
        embeddings = np.array(embeddings)
        embeddings = np.around(embeddings, decimals=2)[0]
        toReturn = ""
        for node in sorted(self.state_object_names):
            toReturn += node + " " + str(list(embeddings[self.node_dict[node]])) + "\n"
        return toReturn

    def get_node_dict(self):
        return self.node_dict
