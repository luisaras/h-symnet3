#!/usr/bin/env python3
# =============================================================================
import sys, os, time, random
import numpy as np
import tensorflow as tf

curr_dir_path = os.path.dirname(os.path.realpath(__file__))
parent_dir_path = os.path.abspath(os.path.join(curr_dir_path,"..",".."))
if parent_dir_path not in sys.path:
    sys.path = [parent_dir_path] + sys.path

from multi_train.supervised import *

evaluator = TrainEvaluator()
def validate_async(policy_monitor):
    num_episodes = my_config.num_validation_episodes
    all_args = {
        env.get_instance_num(): (policy_monitor.network, [env], num_episodes, i) 
            for i, env in enumerate(policy_monitor.envs)
    }
    results_all_instances = evaluator.evaluate_all(all_args)
    ep_log = []
    means = []
    for env in policy_monitor.envs:
        results = results_all_instances[env.get_instance_num()]
        mean_creward = results["creward_means"][0]
        ep_crewards = results["ep_crewards"][0]
        ep_lengths = results["ep_lengths"][0]
        ep_times = results["ep_times"][0]
        ep_log.append((env, ep_crewards, ep_lengths, ep_times))
        means.append(mean_creward)
    return means, ep_log

def validate(policy_monitor):
    results = policy_monitor.eval_policy(num_episodes=my_config.num_validation_episodes)
    ep_log = zip(policy_monitor.envs, results["ep_crewards"], results["ep_lengths"], results["ep_times"])
    return results["creward_means"], ep_log

# Performs one network update from the given batch (x, y). 
# Returns two values the policy loss and the aux loss (None if not enabled).
# @tf.function
def train_step(network, x, y, env, loss_fn, optimizer, multiplier=0.0):
    if my_config.add_aux_loss:
        with tf.GradientTape() as policynet_tape:
            policynet_pred, dist_attn_coef = network.policy_prediction(x, env, return_attn_coef=True, training=True)
            policynet_loss = tf.keras.losses.BinaryCrossentropy(from_logits=False)(y, policynet_pred)
            if my_config.use_fluent_for_kl:
                random_node = tf.constant(env.get_random_fluent_node(), dtype=tf.int32)
            else:
                random_node = tf.constant(env.get_random_node(), dtype=tf.int32)
            
            random_heads = tf.constant(random.sample(list(np.arange(0, dist_attn_coef.shape[3])), k=2), dtype=tf.int32)
            attn_coef0 = dist_attn_coef[:,random_node,:,random_heads[0]] # shape-> BXN
            attn_coef1 = dist_attn_coef[:,random_node,:,random_heads[1]] # shape-> BXN

            aux_loss = tf.keras.losses.KLDivergence(reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE)(attn_coef0, attn_coef1)
            total_loss = policynet_loss - multiplier * aux_loss

        grads_of_policynet = policynet_tape.gradient(total_loss, network.trainable_variables)
        grads_of_policynet = tf.clip_by_global_norm(grads_of_policynet, my_config.grad_clip_value)

        optimizer.apply_gradients(zip(grads_of_policynet[0], network.trainable_variables))
        return policynet_loss, aux_loss

    else:
        with tf.GradientTape() as policynet_tape:
            policynet_pred = network.policy_prediction(x, env)
            policynet_loss = loss_fn(y, policynet_pred)
        grads_of_policynet = policynet_tape.gradient(policynet_loss, network.trainable_variables)
        grads_of_policynet = tf.clip_by_global_norm(grads_of_policynet, my_config.grad_clip_value)

        optimizer.apply_gradients(zip(grads_of_policynet[0], network.trainable_variables))
        return policynet_loss, None

# Trains for the given number of epochs.
# Each epoch uses the entire dataset of each instance to perform updates.
def train(model_dir, ckpt_dir, log_file=None):
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
    tf.keras.backend.set_floatx('float64')

    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logical_gpus = tf.config.experimental.list_logical_devices('GPU')
            print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
        except RuntimeError as e:
            print(e)

    train_instances, val_instances = helper.get_instance_names()
    train_envs = helper.make_envs(train_instances)
    print("Envs created.")

    network, model_factory = evaluator.create_model_factory(ckpt_dir, train_envs[0])

    # Load weights
    step = 0
    start_epoch = 0
    if my_config.use_pretrained:
        model_factory.load_ckpt(ckpt_num=None)
        print("Loaded model from checkpoint: " + str(model_factory.ckpt_manager.latest_checkpoint))
        step = network.trained_steps.numpy()
        start_epoch = network.trained_epochs.numpy()

    policy_monitor = evaluator.create_policy_monitor(helper.make_envs(val_instances), network)
    print("Created policy monitor.")

    #validate_async(policy_monitor)

    # SUPERVISED TRAINING STARTS
    # Training dataset
    batch_size = my_config.batch_size # fixed at 32
    dataset_ob = SupervisedDataset(train_envs, batch_size)
    print("Loaded datasets.")

    sys.exit(0)

    # Loss Function
    loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)
    grad_clip_value = my_config.grad_clip_value
    best_val_reward = -float('inf')
    best_ckpt = ""
    ckpt_log = []
    for epoch in range(start_epoch, my_config.train_epochs):
        print("\n\n------Start of epoch %d" % (epoch,))
        for env, states, actions in dataset_ob:
            # Get samples from the current instance's dataset
            total_size = len(states)
            cur_loc = 0

            # Uses all samples to train
            while cur_loc < total_size:
                # Take them in batches
                if cur_loc + batch_size < total_size:
                    x = states[cur_loc: cur_loc + batch_size]
                    y = actions[cur_loc: cur_loc + batch_size]
                    cur_loc += batch_size
                else:
                    x = states[cur_loc:]
                    y = actions[cur_loc:]
                    cur_loc = total_size+1

                kl_multiplier = 0
                if my_config.add_aux_loss:
                    if my_config.decay_aux_loss:
                        if step < 2000:
                            kl_multiplier = 0.1
                        elif 2000 <= step < 3000:
                            kl_multiplier = 0.1 * (3000 - step) / 1000
                    else:
                        kl_multiplier = 0.1

                start_time = time.time()
                # Each batch_size samples, do an update
                loss_value, aux_value = train_step(network, x, y, env,
                    loss_fn=loss_fn,
                    optimizer=model_factory.policynet_optim,
                    multiplier=kl_multiplier)
                ckpt_log.append((epoch, ins, time.time() - start_time, loss_value))
                step += 1
                network.trained_steps.assign(step)

            ins = env.get_instance_num()
            if my_config.add_aux_loss:
                print("Instance %d \t| Total steps: %d | Imitation loss: %.4f | KL loss: %.4f | KL multiplier: %.4f" % (ins, step-1, float(loss_value), float(aux_value), multiplier))
            else:
                print("Instance %d \t| Total steps: %d | Imitation loss: %.4f" % (ins, step-1, float(loss_value)))
        
        network.trained_epochs.assign(epoch)

        # Validation
        if (epoch % my_config.ckpt_freq) == my_config.ckpt_freq-1:
            save_path = model_factory.save_ckpt()
            time.sleep(5)
            crewards, ep_log = validate_async(policy_monitor)
            if log_file is not None:
                helper.log_checkpoint_rewards(log_file, crewards, model_factory.get_ckpt_num())
            # Log best and current mean total rewards.
            val_reward = np.mean(crewards)
            print(f"This checkpoint has a reward of {val_reward}, best is {best_val_reward}.")
            if not my_config.keep_ckpts:
                if val_reward <= best_val_reward:
                    os.remove(save_path + ".index")
                    os.remove(save_path + ".data-00000-of-00001")
                    print("Deleting this.")
                else:
                    if best_ckpt != "":
                        os.remove(best_ckpt + ".index")
                        os.remove(best_ckpt + ".data-00000-of-00001")
                    best_ckpt = save_path
                    print("Deleting previous.")
            best_val_reward = max(best_val_reward, val_reward)
            helper.write_checkpoint_results(save_path, ckpt_log, ep_log)
            ckpt_log = []

    for env in train_envs + policy_monitor.envs:
        env.close()

if __name__ == '__main__':
    config_file = sys.argv[1] if len(sys.argv) > 1 else None
    helper.load_config(config_file)
    evaluator.num_threads = my_config.num_threads 
    
    model_dir, ckpt_dir, log_file = helper.get_model_dir(config_file, create=True)
    if my_config.restore_config:
        helper.restore_settings(model_dir)

    print("Domain: ", my_config.domain)
    print("Model dir: ", my_config.model_dir)
    print(my_config.train_instance, my_config.test_instance)
    train(model_dir, ckpt_dir, log_file)
