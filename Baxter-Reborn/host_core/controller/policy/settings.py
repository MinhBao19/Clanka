"""Strict, independent pose-to-action policy configuration."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
import numpy as np
import yaml


@dataclass(frozen=True)
class PolicySettings:
    backend: str
    checkpoints: Mapping[str, str]
    maximum_action_rad: float
    maximum_cost_increase: float
    require_improvement: bool
    evolutionary_horizon: int
    evolutionary_population: int
    evolutionary_iterations: int
    evolutionary_sigma: float
    evolutionary_action_penalty: float
    evolutionary_seed: int
    maximum_policy_seconds: float
    evolutionary_warm_start: bool


def load_policy_settings(path):
    path = Path(path).expanduser().resolve()
    with path.open(encoding='utf-8') as stream:
        root = yaml.safe_load(stream)
    if not isinstance(root, dict) or str(root.get('schema_version')) != '1.0':
        raise ValueError('Policy YAML requires schema_version: "1.0"')
    backend = root.get('backend')
    if backend not in ('neural', 'evolutionary'):
        raise ValueError('backend must be neural or evolutionary')
    section = root.get('policy')
    if not isinstance(section, dict):
        raise ValueError('Missing policy section')
    required = ('checkpoints', 'maximum_action_rad', 'maximum_cost_increase',
                'require_improvement', 'evolutionary_horizon', 'evolutionary_population',
                'evolutionary_iterations', 'evolutionary_sigma',
                'evolutionary_action_penalty', 'evolutionary_seed', 'maximum_policy_seconds',
                'evolutionary_warm_start')
    for key in required:
        if key not in section:
            raise ValueError('Missing policy setting: ' + key)
    checkpoints = section['checkpoints']
    if not isinstance(checkpoints, dict):
        raise ValueError('policy.checkpoints must be a mapping')
    checkpoints = {str(k): str((path.parent / str(v)).resolve()) if not Path(str(v)).is_absolute() else str(v)
                   for k, v in checkpoints.items()}
    numeric = {key: float(section[key]) for key in ('maximum_action_rad', 'maximum_cost_increase',
               'evolutionary_sigma', 'evolutionary_action_penalty', 'maximum_policy_seconds')}
    if any(not np.isfinite(v) for v in numeric.values()):
        raise ValueError('Policy numeric settings must be finite')
    if not (0 < numeric['maximum_action_rad'] <= 0.1):
        raise ValueError('maximum_action_rad must be within (0, 0.1] for experimental safety')
    if numeric['maximum_cost_increase'] < 0 or numeric['evolutionary_action_penalty'] < 0:
        raise ValueError('Cost penalties must be non-negative')
    if numeric['evolutionary_sigma'] <= 0 or numeric['maximum_policy_seconds'] <= 0:
        raise ValueError('Evolution sigma and time budget must be positive')
    integers = {key: int(section[key]) for key in ('evolutionary_horizon', 'evolutionary_population',
                                                 'evolutionary_iterations', 'evolutionary_seed')}
    if not (1 <= integers['evolutionary_horizon'] <= 8 and
            4 <= integers['evolutionary_population'] <= 128 and
            1 <= integers['evolutionary_iterations'] <= 200):
        raise ValueError('Evolution horizon/population/iterations outside supported bounds')
    if not isinstance(section['require_improvement'], bool) or not isinstance(section['evolutionary_warm_start'], bool):
        raise ValueError('require_improvement/evolutionary_warm_start must be booleans')
    return PolicySettings(backend=backend, checkpoints=checkpoints,
                          maximum_action_rad=numeric['maximum_action_rad'],
                          maximum_cost_increase=numeric['maximum_cost_increase'],
                          require_improvement=section['require_improvement'],
                          evolutionary_horizon=integers['evolutionary_horizon'],
                          evolutionary_population=integers['evolutionary_population'],
                          evolutionary_iterations=integers['evolutionary_iterations'],
                          evolutionary_sigma=numeric['evolutionary_sigma'],
                          evolutionary_action_penalty=numeric['evolutionary_action_penalty'],
                          evolutionary_seed=integers['evolutionary_seed'],
                          maximum_policy_seconds=numeric['maximum_policy_seconds'],
                          evolutionary_warm_start=section['evolutionary_warm_start'])
