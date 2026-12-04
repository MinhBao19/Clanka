from pathlib import Path

import yaml

from robotsim.configuration.schema import RobotSimConfig


class ConfigurationError(RuntimeError):
    """Raised when a RobotSim configuration cannot be loaded."""


class ConfigLoader:

    def __init__(self, project_root: str | Path):

        self.project_root = Path(project_root).resolve()

    def resolve_path(self, path: str | Path) -> Path:

        path = Path(path)

        if not path.is_absolute():
            path = self.project_root / path

        return path.resolve()

    def _resolve_robot(self, robot):

        robot.model_path = self.resolve_path(
            robot.model_path
        )

        if not robot.model_path.is_file():

            raise ConfigurationError(
                f"Robot model not found: {robot.model_path}"
            )

    def load(
        self,
        config_path: str | Path = "configs/simulation.yaml",
    ) -> RobotSimConfig:

        path = self.resolve_path(config_path)

        if not path.is_file():

            raise ConfigurationError(
                f"Configuration file not found: {path}"
            )

        try:

            with path.open("r", encoding="utf-8") as file:

                raw_config = yaml.safe_load(file)

            config = RobotSimConfig.model_validate(
                raw_config
            )

        except (OSError, ValueError, yaml.YAMLError) as exc:

            raise ConfigurationError(
                f"Failed to load configuration: {path}\n{exc}"
            ) from exc

        if config.robot is not None:

            self._resolve_robot(config.robot)

        if config.scene is not None:

            for robot in config.scene.robots:

                self._resolve_robot(robot)

        return config

    def _serialise_robot_path(self, robot_data):

        model_path = Path(
            robot_data["model_path"]
        )

        if model_path.is_absolute():

            try:

                robot_data["model_path"] = str(
                    model_path.relative_to(
                        self.project_root
                    )
                )

            except ValueError:

                pass

    def save(
        self,
        config: RobotSimConfig,
        config_path: str | Path,
    ) -> Path:

        path = self.resolve_path(config_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        data = config.model_dump(mode="json")

        if data["robot"] is not None:

            self._serialise_robot_path(
                data["robot"]
            )

        else:

            del data["robot"]

        if data["scene"] is not None:

            for robot in data["scene"]["robots"]:

                self._serialise_robot_path(robot)

        else:

            del data["scene"]

        with path.open("w", encoding="utf-8") as file:

            yaml.safe_dump(
                data,
                file,
                sort_keys=False,
                default_flow_style=False,
            )

        return path