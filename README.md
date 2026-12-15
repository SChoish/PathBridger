# PathBridger

**[Project Page & Rollout Demos](https://schoish.github.io/PathBridger/)** · **[Paper (arXiv v2)](https://arxiv.org/abs/2608.29061v2)**

Official implementation of [PathBridger: Subgoal Bridges for Offline Goal-Conditioned Reinforcement Learning](https://arxiv.org/abs/2608.29061).

![PathBridger architecture](assets/architecture.jpg)

PathBridger proposes a subgoal, builds a state-space bridge to it, and decodes the first five transitions into actions. PBF uses a rectified-flow proposer and PBG uses a Gaussian proposer.

## Install

Use Python 3.10 or later and install JAX for your accelerator.

```bash
git clone https://github.com/SChoish/PathBridger.git
cd PathBridger
pip install -e .
```

## Train

Train PBF on OGBench Cube Double from the repository root:

```bash
python main.py --agent=configs/pbf_cube_double.yaml --run_dir=exp/cube_double --seed=0
```

OGBench downloads the dataset on first use. To use a local copy, add `--dataset_dir=/path/to/ogbench`. Choose a preset from [configs](configs/) to change the environment or train PBG.

See the [experiment guide](experiments/README.md) for checkpoint evaluation, the eight environments, and commands to reproduce PBF and PBG runs.

## Citation

```bibtex
@article{choi2026pathbridger,
  title   = {PathBridger: Subgoal Bridges for Offline Goal-Conditioned Reinforcement Learning},
  author  = {Choi, Soohyun and Cho, Seonvin and Hong, Songnam},
  journal = {arXiv preprint arXiv:2608.29061},
  year    = {2026}
}
```
