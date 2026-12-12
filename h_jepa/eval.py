import os

os.environ['MUJOCO_GL'] = 'egl'

import hydra
from omegaconf import DictConfig

from planning_eval import run_planning_eval


@hydra.main(version_base=None, config_path='config/eval', config_name='pusht_l2')
def run(cfg: DictConfig):
    run_planning_eval(cfg)


if __name__ == '__main__':
    run()
