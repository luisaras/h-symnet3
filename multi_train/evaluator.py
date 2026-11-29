import os, sys, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

class Evaluator:

    def __init__(self, num_threads=1):
        self.num_threads = num_threads

    def evaluate_once(self, policy_monitor, num_episodes):
        print("In process:", process_index)
        results = policy_monitor.eval_policy(num_episodes=num_episodes)
        print("Rewards:", results["ep_crewards"])
        return results

    def evaluate_all(self, all_args):
        results_all_instances = {}
        if self.num_threads == 1:
            for instance, arg in all_args.items():
                results_all_instances[instance] = self.evaluate_once(*arg)
            return results_all_instances
        with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
            futures = {executor.submit(self.evaluate_once, *arg): instance for instance, arg in all_args.items()}
            for future in as_completed(futures.keys()):
                instance = futures[future]
                try:
                    results_all_instances[instance] = future.result()
                except Exception as exc:
                    print(f"Thread for inst {instance} generated an exception: {exc}", file=sys.stderr)
                    traceback.print_exc()
                    os._exit(1)
        return results_all_instances