"""Validated offline scene drafts; never mutate a running physics model."""
import os
import re
import tempfile
from pathlib import Path
import yaml
from fastapi import APIRouter, HTTPException
from robotsim.configuration.schema import RobotSimConfig


def router(engine, root=Path.cwd()):
    root = Path(root).resolve()
    folder = root / 'configs' / 'workspaces'
    assets = root / 'assets' / 'robots'
    r = APIRouter(prefix='/api/v1/workspaces')

    def path(name):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name):
            raise HTTPException(422, 'Invalid workspace name')
        return folder / (name + '.yaml')

    def validate(data):
        config = RobotSimConfig.model_validate(data)
        robots = [config.robot] if config.robot else config.scene.robots
        for robot in robots:
            model = (root / robot.model_path).resolve()
            if not model.is_relative_to(assets.resolve()) or not model.is_file() or model.suffix != '.xml':
                raise HTTPException(422, 'Model must be an existing robot XML under assets/robots')
            robot.model_path = model.relative_to(root)
        return config.model_dump(mode='json', exclude_none=True)

    @r.get('/current')
    def current():
        return validate(engine.config.model_dump(mode='json'))

    @r.get('/assets')
    def catalog():
        return sorted(str(p.relative_to(root)) for p in assets.rglob('*.xml') if p.resolve().is_relative_to(assets.resolve()))

    @r.get('')
    def listing():
        return sorted(p.stem for p in folder.glob('*.yaml'))

    @r.post('/validate')
    def check(data: dict):
        return validate(data)

    @r.get('/draft/{name}')
    def load(name: str):
        p = path(name)
        if not p.is_file():
            raise HTTPException(404, 'Workspace not found')
        return validate(yaml.safe_load(p.read_text()))

    @r.post('/draft/{name}')
    def save(name: str, data: dict):
        validated = validate(data)
        p = path(name)
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', dir=folder, delete=False) as f:
            temporary = f.name
            yaml.safe_dump(validated, f, sort_keys=False)
        try:
            os.replace(temporary, p)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return {'path': str(p.relative_to(root))}

    return r
