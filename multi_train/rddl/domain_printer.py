import numpy as np
import json, re
from tabulate import tabulate

class DomainPrinter:

    def __init__(self, instance_parser)
        self.object_name_to_type = instance_parser.object_name_to_type
        self.param_tuples = instance_parser.param_tuples

    def get_state_repr(self, state: tuple) -> str:
        s = {}
        for key, index in self.var_to_num.items():
            s[key] = int(state[index])
        return s

    def get_action_repr(self, action_probs=[], action=False) -> str:
        if len(action_probs) == 0:
            for key, val in self.action_to_num.items():
                if val == action:
                    return key
            return "noop"
        action_probs = np.around(action_probs, decimals=2)
        mapping = {'noop': action_probs[0]}
        max_action = None
        if action == False:
            action = np.argmax(action_probs, axis=0)
        for key, val in self.action_to_num.items():
            mapping[key] = action_probs[val]
            if val == action:
                max_action = key
        return str(mapping) + "\n" + str(max_action) + "\n"

class NavigationPrinter(DomainPrinter):
    def get_state_repr(self, state: tuple) -> str:
        #state = np.array(state)
        num_x = 0
        num_y = 0
        mapping = []
        for _, k in self.object_name_to_type.items():
            if k == 'xpos':
                num_x += 1
            elif k == 'ypos':
                num_y += 1
        r_at = -1
        for k in self.param_tuples:
            x, y = tuple(k.split(','))
            xn = int(x[1:])
            yn = int(y[1:])
            pos = self.var_to_num['robot-at({})'.format(k)]  # Robot At value
            val = state[pos]
            if val == 1:
                r_at = (xn, yn)
                # print("r_at", r_at)
            goal = self.param_nf_of_objects_values[k][5]  # Goal value
            if goal == 1 and val == 0:
                val = -1
                g_at = (xn, yn)
                # print("g_at", g_at)
            elif goal == 1 and val == 1:
                val = 2
                g_at = (xn, yn)
                # print("g_at", g_at)
            mapping.append((xn, yn, val))
        mapping.sort(key=lambda x: (-x[1], x[0]))
        state_repr = np.array([a[-1] for a in mapping]).reshape((num_y, num_x))
        return np.array_str(state_repr) + "\n"

class CrossingTrafficPrinter(DomainPrinter):
    def get_state_repr(self, state: tuple) -> str:
        num_x = 0
        num_y = 0
        mapping = []
        for _, k in self.object_name_to_type.items():
            if k == 'xpos':
                num_x += 1
            elif k == 'ypos':
                num_y += 1
        for k in self.param_tuples:
            x, y = tuple(k.split(','))
            xn = int(x[1:])
            yn = int(y[1:])
            pos = self.var_to_num['robot-at({})'.format(k)]  # Robot
            val = state[pos]
            try:
                pos = self.var_to_num['obstacle-at({})'.format(k)]
                val2 = state[pos]
                if val2 == 1:
                    if val == 1:
                        val = 3  # Robot collide with obstacle
                    else:
                        val = 2  # Obstacle
            except Exception as _:
                pass
            if val == 1 or val == 0:
                goal = self.param_nf_of_objects_values[k][-1]  # Goal value
                if goal == 1 and val == 0:
                    val = 4
                if goal == 1 and val == 1:
                    val = 5
            mapping.append((xn, yn, val))
        mapping.sort(key=lambda x: (-x[1], x[0]))
        s = np.array([a[-1] for a in mapping]).reshape((num_y, num_x))
        return np.array_str(s) + "\n"

class TamariskPrinter(DomainPrinter):
    def get_state_repr(self, state: tuple) -> str:
        reach = {}
        for node in self.param_tuples:
            tamarisk = state[self.var_to_num['tamarisk-at(' + node + ')']]
            native = state[self.var_to_num['native-at(' + node + ')']]
            if tamarisk == 1 and native == 1:
                val = "F"
            elif tamarisk == 1:
                val = "T"
            elif native == 1:
                val = "N"
            else:
                val = 0
            reachNum = node[1]
            if reachNum not in reach.keys():
                reach[reachNum] = dict()
            slotNum = node[3]
            reach[reachNum][slotNum] = val
        toReturn = ""
        for key in sorted(reach.keys()):
            for slot in sorted(reach[key].keys()):
                toReturn = toReturn + str(reach[key][slot]) + " "
            toReturn = toReturn + "\n"
        return toReturn

class AcademicAdvisingPrinter(DomainPrinter):
    def get_state_repr(self, state: tuple) -> str:
        state_repr = "Goal : "
        for key, item in self.param_nf_of_objects_values.items():
            if item[0] == 1:  # Goal course
                state_repr = state_repr + key + ", "  # Added Goal Courses
        state_repr = state_repr + "\nTaken :"
        for node in self.param_tuples:
            if state[self.var_to_num['taken(' + node + ')']] == 1:
                state_repr = state_repr + node + ", "
        state_repr = state_repr + "\nPassed :"
        for node in self.param_tuples:
            if state[self.var_to_num['passed(' + node + ')']] == 1:
                state_repr = state_repr + node + ", "
        state_repr = state_repr + "\n"
        return state_repr

class GameOfLifePrinter(DomainPrinter):
    def get_state_repr(self, state: tuple) -> str:
        num_x = 0
        num_y = 0
        mapping = []
        for _, k in self.object_name_to_type.items():
            if k == 'x_pos':
                num_x += 1
            elif k == 'y_pos':
                num_y += 1
        for k in self.param_tuples:
            x, y = tuple(k.split(','))
            xn = int(x[1:])
            yn = int(y[1:])
            pos = self.var_to_num['alive({})'.format(k)]  # Robot At value
            val = state[pos]
            mapping.append((xn, yn, val))
        mapping.sort(key=lambda x: (x[1], x[0]))
        s = np.array([a[-1] for a in mapping]).reshape((num_y, num_x))
        return tabulate(s, tablefmt='fancy_grid', stralign='center')

class SysAdminPrinter(DomainPrinter):
    def get_state_repr(self, state: tuple) -> str:
        count = dict()
        values = dict()
        for k in self.param_tuples:
            pos = self.var_to_num['running({})'.format(k)]
            values[int(k[1:])] = state[pos]
            count[int(k[1:])] = 0
        toReturn = ["", "", ""]
        for k in sorted(count.keys()):
            toReturn[0] += str(k) + " "
            toReturn[1] += str(values[k]) + " "
        return toReturn[0] + "\n" + toReturn[1] + "\n"

class WildfirePrinter(DomainPrinter):
    def get_state_repr(self, state: tuple) -> str:
        num_x = 0
        num_y = 0
        mapping = []
        fuel_mapping = []
        for _, k in self.object_name_to_type.items():
            if k == 'x_pos':
                num_x += 1
            elif k == 'y_pos':
                num_y += 1
        for k in self.param_tuples:
            x, y = tuple(k.split(','))
            xn = int(x[1:])
            yn = int(y[1:])
            pos = self.var_to_num['burning({})'.format(k)]
            val = state[pos]
            target = self.param_nf_of_objects_values[k][0]
            if target == 1:
                if val == 1:
                    val = 2
                else:
                    val = -1
            mapping.append((xn, yn, val))
            pos = self.var_to_num['out-of-fuel({})'.format(k)]
            val = 1 - int(state[pos])
            fuel_mapping.append((xn, yn, val))
        mapping.sort(key=lambda x: (x[1], x[0]))
        fuel_mapping.sort(key=lambda x: (x[1], x[0]))
        s = np.array([a[-1] for a in mapping]).reshape((num_y, num_x))
        fs = np.array([a[-1] for a in fuel_mapping]).reshape((num_y, num_x))
        return np.array_str(s) + "\nFuel\n" + np.array_str(fs)

class TrafficPrinter(DomainPrinter):
    def get_state_repr(self, state: tuple) -> str:
        num_x, num_y = 0, 0
        cells = set()
        intersections = set()
        for k in sorted(self.param_tuples):
            ca_pos = k.find('ca')
            if ca_pos == -1:
                ia_pos = k.find('ia')
                a_pos = k.find('a', 2)
                x = int(k[ia_pos + 2:a_pos])
                y = int(k[a_pos + 1:])
                intersections.add((x, y))
            else:
                a_pos = k.find('a', 2)
                x = int(k[ca_pos + 2:a_pos])
                y = int(k[a_pos + 1:])
                cells.add((x, y))
            if x > num_x:
                num_x = x
            if y > num_y:
                num_y = y
        toReturn = ""
        intersectionVals = {}
        for y in range(num_y):
            for x in range(num_x):
                if (x + 1, y + 1) in cells:
                    pos = self.var_to_num['occupied({})'.format('ca' + str(x + 1) + 'a' + str(y + 1))]
                    if state[pos] == 1:
                        toReturn = toReturn + "O "
                    else:
                        toReturn = toReturn + "C "
                elif (x + 1, y + 1) in intersections:
                    pos = self.var_to_num['light-signal1({})'.format('ia' + str(x + 1) + 'a' + str(y + 1))]
                    light1 = state[pos]
                    pos = self.var_to_num['light-signal2({})'.format('ia' + str(x + 1) + 'a' + str(y + 1))]
                    light2 = state[pos]
                    if light1 == 1 and light2 == 1:
                        intersectionVals[(x + 1, y + 1)] = "Red"
                    elif light1 == 0 and light2 == 0:
                        intersectionVals[(x + 1, y + 1)] = "Red"
                    elif light1 == 0 and light2 == 1:
                        intersectionVals[(x + 1, y + 1)] = "NS"
                    else:
                        intersectionVals[(x + 1, y + 1)] = "EW"
                    toReturn = toReturn + "X "
                else:
                    toReturn = toReturn + "  "
            toReturn = toReturn + "\n"
        for key in sorted(intersectionVals.keys()):
            toReturn = toReturn + str(key) + " " + intersectionVals[key] + "\n"
        return toReturn

class TriangleTireworldPrinter(DomainPrinter):
    def get_state_repr(self, state: tuple) -> str:
        num_x, num_y = 0, 0
        locations = set()
        mapping = dict()
        spare_mapping = dict()
        for k in sorted(self.param_tuples):
            la_pos = k.find('la')
            a_pos = k.find('a', 2)
            x = int(k[la_pos + 2:a_pos])
            y = int(k[a_pos + 1:])
            locations.add((x, y))
            if x > num_x:
                num_x = x
            if y > num_y:
                num_y = y
            pos = self.var_to_num['vehicle-at({})'.format(k)]
            val = state[pos]
            target = self.param_nf_of_objects_values[k][0]
            if target == 1:
                if val == 1:
                    val = 3
                else:
                    val = 2
            mapping[(x, y)] = str(val)
            try:
                pos = self.var_to_num['spare-in({})'.format(k)]
                val = state[pos]
                if val == 1:
                    spare_mapping[(x, y)] = "S"
                else:
                    spare_mapping[(x, y)] = "0"
            except KeyError:
                spare_mapping[(x, y)] = "0"
        toReturn = ""
        toReturnSpare = ""
        for i in range(num_y, 0, -1):
            for j in range(1, num_x + 1):
                try:
                    toReturn = toReturn + mapping[(j, i)] + ' '
                    toReturnSpare = toReturnSpare + spare_mapping[(j, i)] + ' '
                except KeyError:
                    toReturn = toReturn + "  "
                    toReturnSpare = toReturnSpare + "  "
            toReturn = toReturn + "\n"
            toReturnSpare = toReturnSpare + "\n"
        return toReturn + toReturnSpare + "HasSpare:" + str(
            state[self.var_to_num['hasspare']]) + "\nFlatTire:" + str(
            1 - state[self.var_to_num['not-flattire']])

class ReconPrinter(DomainPrinter):
    def get_state_repr(self, state: tuple) -> str:  
        num_x, num_y, num_objects = 0, 0, 0
        for node in self.param_tuples:
            if re.match(r'^x((\d)+)$', node):
                num_x += 1
            elif re.match(r'^y((\d)+)$', node):
                num_y += 1
            elif re.match(r'^o((\d)+)$', node):
                num_objects += 1
        
        cell_description = [[[] for _ in range(num_x)] for _ in range(num_y)]
        
        for i in range(num_y):
            for j in range(num_x):
                if state[self.var_to_num[f'agentAt(a1,x{j},y{i})']]:
                    cell_description[i][j].append('a1')
                
                if f'x{j},y{i}' in self.param_nf_of_objects_values_names:
                    base_index = self.param_nf_of_objects_values_names[f'x{j},y{i}'].index('BASE')
                    hazard_index = self.param_nf_of_objects_values_names[f'x{j},y{i}'].index('HAZARD')
                    if self.param_nf_of_objects_values[f'x{j},y{i}'][base_index]:
                        cell_description[i][j].append('BASE')
                    if self.param_nf_of_objects_values[f'x{j},y{i}'][hazard_index]:
                        cell_description[i][j].append('HAZARD')
                
        for o in range(num_objects):
            for i in range(num_y):
                for j in range(num_x):
                    key = f'o{o},x{j},y{i}'
                    if key in self.param_nf_of_objects_values_names:
                        index = self.param_nf_of_objects_values_names[key].index('objAt')
                        if self.param_nf_of_objects_values[key][index]:
                            cell_description[i][j].append(f'o{o}')
        
        
        s = {}
        for key, index in self.var_to_num.items():
            s[key] = int(state[index])
        
        cell_description = [[','.join(cell_description[i][j]) for j in range(num_y)] for i in range(num_x)]
        cell_description.reverse()
        output = tabulate(cell_description, tablefmt='fancy_grid', stralign='center')
        output += "\n\n"

        objects = ['w1', 'l1']
        objects.extend([f'o{o}' for o in range(num_objects)])
        object_state = {o: [] for o in objects}
        for key, index in self.var_to_num.items():
            for o in objects:
                suffix = f'({o})'
                if suffix in key:
                    object_state[o].append(f'{key[:-len(suffix)]}:{state[index]}')

        object_state = {o: ','.join(object_state[o]) for o in object_state}
        object_state_str = json.dumps(object_state, indent=4)
        output += object_state_str
        return output


classes = {
    "navigation": NavigationPrinter,
    "crossing_traffic": CrossingTrafficPrinter,
    "tamarisk": TamariskPrinter,
    "academic_advising": AcademicAdvisingPrinter,
    "game_of_life": GameOfLifePrinter,
    "sysadmin": SysAdminPrinter,
    "wildfire": WildfirePrinter,
    "traffic": TrafficPrinter,
    "recon": ReconPrinter,
    "triangle_tireworld": TriangleTireworldPrinter,
}

def make(domain, instance_parser):
    if domain in classes:
        c = classes[domain]
    else:
        c = DomainPrinter
    return c(instance_parser)