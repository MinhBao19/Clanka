import argparse
from pathlib import Path

import uvicorn

from robotsim.configuration import ConfigLoader

from robotsim.core import SimulationEngine

from .app import create_app


def main():

    parser = argparse.ArgumentParser(

        description="RobotSim communication server"
    )

    parser.add_argument(

        "--root",

        type=Path,

        default=Path.cwd(),
    )

    parser.add_argument(

        "--config",

        default="configs/multi_robot.yaml",
    )

    parser.add_argument(

        "--host",

        default="127.0.0.1",
    )

    parser.add_argument(

        "--port",

        type=int,

        default=8000,
    )

    parser.add_argument(

        "--autostart",

        action="store_true",
    )

    parser.add_argument(

        "--origin",

        action="append",

        default=[],
    )

    args = parser.parse_args()

    root = args.root.resolve()

    config = ConfigLoader(root).load(
        root / args.config
    )

    origins = (

        "http://localhost:8080",

        "http://127.0.0.1:8080",

        "http://localhost:5173",

        "http://127.0.0.1:5173",

        *args.origin,
    )

    with SimulationEngine(config) as engine:

        # Initialise static rendering assets before
        # starting the server or simulation.

        engine.get_rendering_metadata()

        engine.get_asset_manifest()

        if args.autostart:

            engine.start()

        app = create_app(

            engine,

            allowed_origins=origins,
        )

        uvicorn.run(

            app,

            host=args.host,

            port=args.port,

            workers=1,

            log_level="info",
        )


if __name__ == "__main__":

    main()
