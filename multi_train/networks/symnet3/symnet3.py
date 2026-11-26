import tensorflow as tf
from .unet import GATConvLayer, GATConvLayerDistance
from .action_decoder import ActionDecoder, get_activation_fn
import numpy as np
import pdb

symnet_params = {"channels", "num_postprocess", "num_preprocess", "attn_heads", "dropout_rate", "conv_type", "num_edge_types", "use_shared_gat"}
gat_params = {"channels", "attn_heads", "dropout_rate", "conv_type", "num_edge_types", "use_shared_gat"}

class SymNet3(tf.keras.Model):
    def __init__(self, general_params, se_params, ad_params, ge_params, tm_params):

        super(SymNet3, self).__init__()

        self.general_params = general_params
        self.se_params = se_params
        self.ad_params = ad_params
        self.ge_params = ge_params
        self.tm_params = tm_params
        self.tfm_params = self.ge_params["tfm_params"]

        self.out_deg = self.general_params["add_out_deg"]
        self.in_deg = self.general_params["add_in_deg"]
        self.bet_cen = self.general_params["add_bet_cen"]
        self.dist_leaves = self.general_params["add_dist_leaves"]
        self.use_bidir_edges = self.general_params["use_bidir_edges"]
        self.make_grid = self.general_params["make_grid"]
        self.remove_attn = self.general_params["remove_attn"]
        self.use_self_loops_in_all_adj = self.general_params["use_self_loops_in_all_adj"]

        self.use_distance_mat = se_params["use_distance_mat"]
        self.se_type = self.se_params["type"]
        self.se_count = self.se_params["num_se"]
        self.se_params["num_edge_types"] = None
        self.use_edge_types = se_params["use_edge_types"]
        self.preprocess_gat = se_params["use_preprocess_layer"]

        if self.use_distance_mat:
            arg_dict = dict((k, self.se_params[k]) for k in gat_params)
            arg_dict["num_edge_types"] = 1 # arg_dict["dbn_edge_types_to_idx"]
            arg_dict["filter_size"] = 1
            arg_dict["concat_last_gat"] = False
            arg_dict["attn_heads"] = se_params["num_dist_attn_heads"]
            arg_dict["return_attn_coef"] = True
            arg_dict["activation"] = get_activation_fn(self.se_params["activation"])
            self.gat_distance_mat = GATConvLayerDistance(**arg_dict)
            print("Built gat_distance_mat")

        if self.use_edge_types:
            self.se_params["num_edge_types"] = self.se_params["num_se"]
        
        if self.preprocess_gat:
            # Input size: number of fluents
            self.se_list_preprocess = self.create_state_encoders(self.se_params["num_preprocess"])
        # Input size: num_preprocess OR number of fluents
        self.se_list_postprocess = self.create_state_encoders(self.se_params["num_postprocess"])
        
        # Input size: num_postprocess
        self.final_node_embedder = self.create_final_encoder(self.se_params["out_dim"])

        self.ge_type = self.ge_params["type"]
        
        self.node_embed_dim = self.se_params["out_dim"]
        self.action_decoders = self.create_action_decoders()

        self.trained_steps = tf.Variable(0, trainable=False) 
        self.trained_epochs = tf.Variable(0, trainable=False) 

    def copy_params(self, source):
        for t, s in zip(self.trainable_variables, source.trainable_variables):
            t.assign(s)  # copies the variables of global model (g) into local model (l)

    def get_ckpt_parts(self):
        ckpt_parts = {}
        ckpt_parts["se_list"] = self.se_list_postprocess
        ckpt_parts["final_node_embedder"] = self.final_node_embedder
        ckpt_parts["next_state_projection"] = self.next_state_projection
        ckpt_parts["reward_projection"] = self.reward_projection
        ckpt_parts["action_decoders"] = self.action_decoders
        return ckpt_parts

    def init_network(self, env):
        initial_state, _ = env.sim.reset()  # Initial state
        self.policy_prediction(states=[initial_state], env=env)

    def create_final_encoder(self, out_dim):
        activation_fn = get_activation_fn(self.se_params['activation'])
        return tf.keras.layers.Dense(units=out_dim, activation=activation_fn)

    def create_state_encoders(self, num_se):
        se_list = []
        activation_fn = get_activation_fn(self.se_params['activation'])
        if self.use_edge_types:
            args = dict((k, self.se_params[k]) for k in gat_params)
            args['filter_size'] = num_se
            args['activation'] = activation_fn
            print(f"Building a GAT with depth {num_se}")
            se_list.append(GATConvLayer(**args))
        else:
            for _ in range(num_se):
                args = dict((k, self.se_params[k]) for k in gat_params)
                args['activation'] = activation_fn
                se_list.append(GATConvLayer(**dict((k, self.se_params[k]) for k in symnet_params)))
        return se_list

    def create_action_decoders(self):
        action_decoders = []
        for _ in range(self.ad_params["num_action_templates"]):
            action_decoders.append(ActionDecoder(self.ad_params))
        return action_decoders

    def get_state_features(self, states: list, env):
        adjacency_matrix = env.get_processed_adj_mat(len(states))
        node_features = env.get_processed_input(states)
        graph_features = env.get_processed_graph_input(states)

        if self.use_bidir_edges:
            adjacency_matrix = adjacency_matrix + tf.transpose(adjacency_matrix, perm=[0, 1, 3, 2])
            adjacency_matrix = tf.clip_by_value(adjacency_matrix, 0, 1)

        return adjacency_matrix, node_features, graph_features

    #@tf.function
    def encode_nodes(self, encoders, node_features, adjacency_matrix):
        # se_embed_l: number of filters X number of states in the batch X number of features per node
        se_embed_l = []
        if self.use_edge_types:
            res = encoders[0](node_features, adjacency_matrix, self.use_self_loops_in_all_adj, self.remove_attn)
            se_embed_l.append(res)
        else:
            for i, se in enumerate(encoders):
                res = se(node_features, adjacency_matrix[i], self.use_self_loops_in_all_adj, self.remove_attn)
                se_embed_l.append(res)
        node_features = tf.concat(se_embed_l, axis=-1) # Number of node features is extended
        return node_features, se_embed_l

    #@tf.function
    def get_global_embedding(self, node_features, graph_features, adjacency_matrix):
        batch_size = node_features.shape[0]
        global_embed_pooled = tf.reduce_max(node_features, axis=1)
        global_embed = tf.reshape(tf.concat([global_embed_pooled, graph_features], axis=1), [batch_size, -1])
        #if self.ge_type == "deep_global_pool":
        #    A = tf.reduce_max(adjacency_matrix, 0)
        #    global_embed_pooled_deep = self.global_embedder_net(node_features, A)
        #    global_embed = tf.concat([global_embed, global_embed_pooled_deep], axis=-1)
        return global_embed

    #@tf.function
    def filter_nodes(self, batch_size, nodes, node_embedding, extend=[]):
        # Select embeddings of nodes
        filtered = [tf.reshape(node_embedding[:, node, :], [batch_size, self.node_embed_dim]) for node in nodes]
        # Number of affected nodes X number of states in the batch X node embed size 
        return tf.concat(filtered + extend, axis=1)

    def get_action_scores(self, states, env, node_embedding, global_features, training):
        action_details = env.get_action_details()
        action_scores = [0 for i in range(len(action_details))]  # Score of each action
        action_affects = env.get_action_affects()
        batch_size = len(states)

        # Number of actions X Number of states in the batch X Number of features 
        action_heuristics = env.get_action_inputs(states)

        for i in range(len(action_details)):
            action_template = action_details[i][0] # Name of lifted action
            eff_nodes = list(action_details[i][1]) # Effect nodes
            arg_nodes = action_details[i][2] # Parameter nodes

            global_embed = [global_features]
            # Sucessor state heuristics
            succ = env.get_successor_input(states, i)
            if succ is not None:
                global_embed.append(succ)
            # Action heuristics
            if action_heuristics is not None:
                global_embed.append(action_heuristics[i])
            global_embed = tf.concat(global_embed, axis=-1) if len(global_embed) > 1 else global_embed[0]

            arg_node_embed = global_embed
            if len(arg_nodes) == 0:  # Unparametrized action
                global_embed = None
            elif len(eff_nodes) > 0:
                # Number of states in the batch X number of affected nodes X node embed size 
                eff_node_embedding = self.filter_nodes(batch_size, eff_nodes, node_embedding)
                eff_node_embedding = tf.reshape(eff_node_embedding, [batch_size, len(eff_nodes), self.node_embed_dim])
                # Max Pool: Number of states in the batch X 1 X node embed size 
                eff_embed_pooled = tf.reduce_max(eff_node_embedding, axis=1)
                # Number of states in the batch X node embed size 
                eff_embed_pooled = tf.reshape(eff_embed_pooled, [batch_size, self.node_embed_dim]) 
                # Number of arg nodes X number of states in the batch X node embed size 
                arg_node_embed = self.filter_nodes(batch_size, arg_nodes, node_embedding, [eff_embed_pooled])
            elif not env.instance_parser.remove_dbn: # Select embeddings of nodes
                # Wildfire case; Treat as NOOP
                if action_affects[action_template]: # IF wildfire
                    action_template = action_details[0][0]
                    global_embed = None
                else:
                    padding = tf.zeros([batch_size, self.node_embed_dim], tf.float64)
                    #arg_embedding_list = [tf.reshape(node_embedding[:, inp, :], [batch_size, self.node_embed_dim]) for inp in arg_nodes]
                    #arg_embed = tf.concat(arg_embedding_list + [padding], tf.float64)], axis= 1)
                    arg_node_embed = self.filter_nodes(batch_size, arg_nodes, node_embedding, [padding])
            else:
                arg_node_embed = self.filter_nodes(batch_size, arg_nodes, node_embedding)

            action_scores[i] = self.action_decoders[action_template]([arg_node_embed, global_embed, training])

        return tf.concat(action_scores, axis=-1)

    #@tf.function
    def encode_distance_features(self, node_features, d, mask):
        batch_size = node_features.shape[0]
        mask = tf.repeat(mask[None,:], batch_size, axis=0)
        d = tf.transpose(d, [1, 0, 2, 3])
        adjacency_matrix_fc = tf.ones_like(d)
        distance_features, dist_attn_coef = self.gat_distance_mat(
            node_features, adjacency_matrix_fc, d, mask, 
            self.use_self_loops_in_all_adj, self.remove_attn, beta=1.0)
        return tf.concat([node_features, distance_features], axis=-1), dist_attn_coef

    def policy_prediction(self, states, env, training=True, return_attn_coef=False, return_node_emb=False):
        # node_features: batch_size X number of nodes per state X number of node fluents
        # graph_features: batch_size X number of state fluents
        # adjacency_matrix: number of layers X batch_size X dest_node X src_node
        adjacency_matrix, node_features, graph_features = self.get_state_features(states, env)
        batch_size = node_features.shape[0]

        if self.preprocess_gat:
            node_features, _ = self.encode_nodes(self.se_list_preprocess, node_features, adjacency_matrix)
            
        if self.use_distance_mat:
            d = env.get_distance_mat(batch_size)
            mask = env.get_distance_mask() # A 2D mask 
            node_features, dist_attn_coef = self.encode_distance_features(node_features, d, mask)

        node_features, se_embed_l = self.encode_nodes(self.se_list_postprocess, node_features, adjacency_matrix)

        # final: number of filters X number of states in the batch X number of features per node
        node_features = self.final_node_embedder(node_features)
        global_features = self.get_global_embedding(node_features, graph_features, adjacency_matrix)

        # scores: number of states X number of grounded actions
        action_scores = self.get_action_scores(states, env, node_features, global_features, training=training)
        logits = tf.nn.softmax(action_scores)

        if return_attn_coef:
            return logits, dist_attn_coef
        elif return_node_emb:
            return logits, se_embed_l
        else:
            return logits
