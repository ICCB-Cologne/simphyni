import logging.config
import os

import yaml

import si_phy.events
import si_phy.evolve
import si_phy.simulate
import si_phy.tools
from si_phy.simulate import simulate_cn_tree

with open(os.path.join(os.path.dirname(__file__), '../logging_conf.yaml'), 'rt') as f:
    config = yaml.safe_load(f.read())
logging.config.dictConfig(config)
