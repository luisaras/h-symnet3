#!/usr/bin/env python3
# =============================================================================
import os, argparse
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({'svg.fonttype': 'none'})  # keep text as text in SVG

METHOD_NAMES = {"standard": "Baseline", 
	"lmc": "w/ LMC (state ony)", 
	"lmc-x1": "w/ LMC (N=5)",
	"lmc-x5": "w/ LMC (N=5)",
	"lmca": "w/ LMC (ASNet)",
	"lmc-x10": "w/ LMC (N=10)",
	"lmc-norm0": "w/ LMC (H-norm)", 
	"lmc-norm1": "w/ LMC (norm)"
}
DOMAIN_NAMES = {
	"navigation_debug": "Navigation", 
	"navigation_ippc1": "Nav (small)", 
	"navigation_ippc2": "Nav (medium)", 
	"navigation_det2": "Det. Nav (medium)", 
	"ex_blocksworld_debug": "Blockworld",
	"ex_blocksworld_ippc1": "Ex. BW (small)",
	"ex_blocksworld_ippc2": "Ex. BW (medium)",
	"ex_blocksworld_det2": "BW (medium)",
	"triangle_tireworld_debug": "Triangle Tireworld", 
	"triangle_tireworld_ippc1": "TTW (small)", 
	"triangle_tireworld_ippc2": "TTW (medium)", 
	# Oter
	"sysadmin_debug": "SysAdmin",
	"academic_advising_debug": "Academic Advising",
}

TEST_INSTANCES = {
	"debug": 1,
	"det2": 10,
	"ippc2": 10
}

ROOT = os.path.join('.', 'multi_train', 'supervised')
MODEL_DIR = 'models'
OUT_DIR = 'plots'
FOLDER_TEMPLATE = "{domain}_{method}"
LOSSES_TEMPLATE = "ckpt-{ckpt}_losses.csv"
REWARDS_TEMPLATE = "ckpt-{ckpt}_rewards.csv"
TEST_RESULTS_FILE = "results.csv"
CKPT_FOLDER = "checkpoints"

def parse_arguments():
	formatter = lambda prog: argparse.ArgumentDefaultsHelpFormatter(
		prog, max_help_position=38
	)
	parser = argparse.ArgumentParser(
		description="Generate plots from model training logs",
		formatter_class=formatter,
	)
	parser.add_argument(	       'domains', help="domain names with setting, e.g. navigation_ippc2 ex_blocksworld_debug",
		type=str, nargs="*")
	parser.add_argument('-m',	 '--methods', help="method (model) names, e.g. standard lmc-x5\n"
												 + "untested methods are just skipped",
		type=str, nargs="*", default=list(METHOD_NAMES.keys()))
	parser.add_argument('-t',	  	'--ckpt', help="model's checkpoint number",
		type=int, default=20)
	parser.add_argument('-r',	  	'--root', help='root folder for output dir and model dir',
		type=str, default=ROOT)
	parser.add_argument('-o',	 '--out_dir', help='output directory for SVGs and CSV',
		type=str, default=OUT_DIR)
	parser.add_argument('-d',  '--model_dir', help='models directory for CSV logs',
		type=str, default=MODEL_DIR)
	parser.add_argument('-e',	  '--epochs', help='number of epochs before each evaluation round',
		type=str, default=10)
	parser.add_argument('-f',	  '--format', help='image format (png, jpg, svg, pdf)',
		type=str, default="png")
	args = parser.parse_args()
	return args

def read_data(input_dir, ckpt, domain, methods, epochs):
	method_dfs = {}
	max_reward = float("-inf")
	min_reward = float("inf")
	max_loss = float("-inf")
	min_loss = float("inf")
	for method in methods:
		folder = os.path.join(input_dir, FOLDER_TEMPLATE.format(domain=domain, method=method), CKPT_FOLDER)
		if not os.path.exists(folder):
			print("Model not trained: " + folder)
			continue
		episodes = []
		losses = []
		for i in range(1, ckpt+1):
			losses_path = os.path.join(folder, LOSSES_TEMPLATE.format(ckpt=i))
			rewards_path = os.path.join(folder, REWARDS_TEMPLATE.format(ckpt=i))
			df_episodes_i = pd.read_csv(rewards_path, delimiter="\t")
			df_episodes_i["epoch"] = i * epochs
			df_losses_i = pd.read_csv(losses_path, delimiter="\t")
			episodes.append(df_episodes_i)
			losses.append(df_losses_i)
		df_episodes = pd.concat(episodes).sort_values("epoch")
		df_losses = pd.concat(losses).sort_values("epoch")
		max_reward = max(max_reward, df_episodes["reward"].max())
		min_reward = min(min_reward, df_episodes["reward"].min())
		max_loss = max(max_loss, df_losses["loss"].max())
		min_loss = min(min_loss, df_losses["loss"].min())
		test_results = os.path.join(input_dir, FOLDER_TEMPLATE.format(domain=domain, method=method), TEST_RESULTS_FILE)
		if os.path.exists(test_results):
			with open(test_results, "r", encoding="utf-8") as f:
				header = [i for i, l in enumerate(f) if l.startswith("ins")][-1]
			df_test = pd.read_csv(test_results, delimiter="\t", skiprows=lambda x: x > 0 and x < header + 1)
		else:
			print(f"Model not tested: " + test_results)
			df_test = None
		method_dfs[method] = (df_episodes, df_losses, df_test)
	return method_dfs, (min_reward, max_reward, min_loss, max_loss)


def generate_all_plots(input_dir: str, out_dir: str, ckpt: int, epochs: int, domain: str, methods: list,ext: str):
	method_dfs, ylims = read_data(input_dir, ckpt, domain, methods, epochs)
	df_avg_episodes_all = []
	methods = []
	for (method, (df_episodes, df_losses, df_test)) in method_dfs.items():
		try: 
			df_avg_episodes = df_episodes.groupby("epoch").mean().reset_index()
			df_avg_losses = df_losses.groupby("epoch").mean().reset_index()

			plot_learning_curve(out_dir, df_avg_episodes, df_avg_losses, method, domain, ext, ylims)
			df_avg_episodes_all.append((method, df_avg_episodes))

			# Determine best reward
			last_val_avg_reward = float(df_avg_episodes["reward"].iloc[-1])

			# Determine convergence
			conv_epoch = estimate_convergence(df_episodes, reported_best_reward=last_val_avg_reward)

			# Total training time
			train_time = float(df_losses["time"].sum())

			# Average eval time
			eval_time = float(df_avg_episodes["time"].iloc[-1])

			test_result = "-"
			test_time = "-"
			if df_test is not None:
				# Mean over all envs
				eps = [col for col in df_test.columns if "ep" in col]
				test_means = df_test[eps].mean(axis=1)
				test_stds = df_test[eps].std(axis=1)
				test_mean = f"{test_means.mean():6.2f}"
				test_std = f"{test_stds.mean():.2f}"
				test_result = test_mean + "+-" + test_std
				if "time" in df_test.columns:
					test_time = f"{df_test["time"].mean():10.2f}"

			methods.append({
				'method': method,
				'val_result': f"{last_val_avg_reward:10.2f}",
				'val_time': f"{eval_time:10.2f}",
				'converged': f"{conv_epoch:10.2f}",
				'train_time': f"{train_time:10.4f}",
				'test_result': test_result,
				'test_time': test_time,
			})
		except Exception as e:
			print(f"Error processing method {method} for domain {domain}")
			raise e

	plot_combined_learning_curve(out_dir, df_avg_episodes_all, domain, ext, ylims)

	df_methods = pd.DataFrame(methods)
	path = os.path.join(out_dir, f'{domain}.csv')
	with open(path, "w") as f:
		cols = df_methods.columns
		formatters = {col: (lambda x: f"{x}\t") for col in cols[:-1]}
		header = [f"{col}\t" for col in cols[:-1]] + [cols[-1]]
		f.write(df_methods.to_string(index=False, header=header, formatters=formatters))
	print('\nSaved comparison table to', path)
	print('\nSummary:')
	print(df_methods.to_string(index=False))
	plot_comparison_bars(out_dir, df_methods, domain, ext, ylims)

	print('\nAll done.\n')


def plot_combined_learning_curve(out_dir: str, df_avg_episodes_all: list, domain: str, ext: str, ylims):
	#ep_episodes = [df['reward'].mean() for df in episodes]
	#ep_epochs = range(1, (len(episodes)+1) * EPOCHS, EPOCHS)
	total_epochs = df_avg_episodes_all[0][1]["epoch"].max()

	# Axis x
	fig, ax = plt.subplots(figsize=(4,4))
	ax.set_xlabel('Epochs')
	ax.set_xlim(1, total_epochs)

	# Axis y: Reward
	ax.set_ylabel('Average Cumulative Reward')
	ax.set_ylim(ylims[0], ylims[1])
	for method, df_avg_episodes in df_avg_episodes_all:
		label = METHOD_NAMES[method]
		ax.plot(df_avg_episodes["epoch"], df_avg_episodes["reward"], linewidth=1.5, label=label)

	ax.set_title(f'{DOMAIN_NAMES[domain]} - All Methods')
	ax.grid(True, linestyle=':', linewidth=0.5)
	ax.legend(loc='best')

	out_path = os.path.join(out_dir, f'{domain}_rewards.{ext}')
	fig.tight_layout()
	fig.savefig(out_path, format=ext)
	plt.close(fig)
	print("Generated combined learning curve: " + out_path)

def plot_learning_curve(out_dir: str, df_avg_episodes, df_avg_losses, method: str, domain: str, ext: str, ylims):
	#ep_episodes = [df['reward'].mean() for df in episodes]
	#ep_epochs = range(1, (len(episodes)+1) * EPOCHS, EPOCHS)
	total_epochs = df_avg_losses["epoch"].max()
	# Axis x
	fig, ax = plt.subplots(figsize=(4,4))
	ax.set_xlabel('Epochs')
	ax.set_xlim(1, total_epochs)

	# Axis y: Reward
	color = "tab:blue"
	ax.set_ylabel('Average Cumulative Reward', color=color)
	ax.tick_params(axis='y', labelcolor=color)
	ax.set_ylim(ylims[0], ylims[1])
	ax.plot(df_avg_episodes["epoch"], df_avg_episodes["reward"], linewidth=1.5, color=color)
	
	# Axis y: Loss
	ax = ax.twinx() 
	color = "tab:red"
	#ax.set_yscale('log')
	ax.set_ylabel('Loss', color=color)
	ax.tick_params(axis='y', labelcolor=color)
	ax.set_ylim(ylims[2], ylims[3])
	ax.plot(df_avg_losses["epoch"], df_avg_losses["loss"], alpha=0.5, linewidth=1, color=color)

	label = METHOD_NAMES[method]
	ax.set_title(f'{label} - {DOMAIN_NAMES[domain]}')
	ax.grid(True, linestyle=':', linewidth=0.5)
	#ax.legend(loc='best')

	out_path = os.path.join(out_dir, f'{method}_{domain}.{ext}')
	fig.tight_layout()
	fig.savefig(out_path, format=ext)
	plt.close(fig)
	print("Generated learning curve: " + out_path)


def plot_comparison_bars(out_dir: str, df_methods, domain: str, ext: str, ylims):
	fig, ax = plt.subplots(figsize=(10,4))
	labels = df_methods["method"]
	values = df_methods["val_result"].fillna(0).astype(float)
	if ylims[0] < ylims[1]:
		values = (values - ylims[0]) / (ylims[1] - ylims[0])
	ax.bar(labels, values)
	ax.set_ylabel('Best average reward in validation')
	ax.set_title('Average reward by method (normalized)')
	ax.set_xticklabels(labels, rotation=45, ha='right')

	out_path = os.path.join(out_dir, f'{domain}.{ext}')
	fig.tight_layout()
	fig.savefig(out_path, format=ext)
	plt.close(fig)


def rolling_mean(a, window):
	if len(a) == 0:
		return np.array([])
	if window <= 1:
		return np.array(a)
	return pd.Series(a).rolling(window=window, min_periods=1, center=False).mean().to_numpy()


def estimate_convergence(df_episodes, reported_best_reward=None):
	"""
	Heuristic to estimate first episode where rolling mean (window=100 or smaller)
	reaches >= 95% of reported_best_reward (or 95% of observed max reward if None).
	Returns dict with episode index (1-based) and cumulative steps (sum of lengths) and
	rolling_mean array used.
	"""
	if df_episodes is None or len(df_episodes) == 0:
		return 0
	rewards = df_episodes['reward'].to_numpy()
	obs_max = float(np.nanmax(rewards))
	if reported_best_reward is None or np.isnan(reported_best_reward):
		target = 0.95 * obs_max
	else:
		target = 0.95 * float(reported_best_reward)
	win = min(100, max(1, len(rewards)//10))
	rm = rolling_mean(rewards, window=win)
	# find first index where rm >= target
	idx = None
	for i, v in enumerate(rm):
		if v >= target:
			idx = i  # 0-based
			break
	if idx is None:
		return 0
	return int(idx+1)


if __name__ == '__main__':
	args = parse_arguments()
	os.makedirs(args.out_dir, exist_ok=True)
	input_dir = os.path.join(args.root, args.model_dir)
	output_dir = os.path.join(args.root, args.out_dir)
	for domain in args.domains:
		generate_all_plots(input_dir, output_dir, args.ckpt, args.epochs, domain, args.methods, args.format)