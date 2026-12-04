import asyncio
import os
from contextlib import suppress
from robotsim.communication.controller import ControllerManager
from .controllers import router as controller_router, UDP, watchdog

from contextlib import asynccontextmanager
from time import monotonic, time

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)

from fastapi.middleware.cors import CORSMiddleware

from fastapi.responses import (
    JSONResponse,
    Response,
)

from robotsim.communication import (
    PROTOCOL_VERSION,
    encode_rendering_frame,
)

from robotsim.core import (
    SimulationEngine,
    SimulationMode,
    LifecycleError,
)

from robotsim.entities import (
    EntityNotFoundError,
    EntityTypeError,
)

from robotsim.rendering import (
    AssetNotFoundError,
    resolve_material,
)

from robotsim.robots import RobotCommandError

from .kinematics import create_kinematics_router

from .schemas import (
    ActuatorControlRequest,
    JointPositionRequest,
    ModeRequest,
    SpeedRequest,
    StepRequest,
)

from .serialization import (
    describe_asset,
    get_asset_arrays,
    to_jsonable,
)


API_PREFIX = "/api/v1"

WS_PREFIX = "/ws/v1"


def create_app(
    engine: SimulationEngine,
    *,
    close_engine: bool = False,
    allowed_origins: tuple[str, ...] = (
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ),
) -> FastAPI:

    manager = ControllerManager(engine)

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(watchdog(manager))
        transport = None
        port = int(os.environ.get("ROBOTSIM_UDP_PORT", "0"))
        if port:
            transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
                lambda: UDP(manager), local_addr=("0.0.0.0", port))

        try:

            yield

        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            if transport:
                transport.close()
            for token in list(manager.sessions):
                manager.release(token)

            if close_engine:

                await asyncio.to_thread(
                    engine.close
                )

    app = FastAPI(

        title="RobotSim API",

        description=(
            "RobotSim simulation, rendering "
            "and robot communication interface."
        ),

        version="0.3.0-alpha.1",

        lifespan=lifespan,
    )

    app.state.engine = engine
    app.state.controllers = manager
    app.include_router(controller_router(manager))
    from .workspaces import router as workspace_router
    app.include_router(workspace_router(engine))
    from .robot_interface import router as interface_router
    app.include_router(interface_router(engine, manager))

    app.include_router(

        create_kinematics_router(engine),

        prefix=API_PREFIX,
    )

    app.add_middleware(

        CORSMiddleware,

        allow_origins=list(allowed_origins),

        allow_credentials=False,

        allow_methods=["GET", "POST"],

        allow_headers=["*"],
    )

    # -------------------------------------------------
    # Exception handling
    # -------------------------------------------------

    @app.exception_handler(LifecycleError)
    async def lifecycle_error_handler(request, exc):

        return JSONResponse(

            status_code=409,

            content={
                "detail": str(exc)
            },
        )

    @app.exception_handler(EntityNotFoundError)
    @app.exception_handler(EntityTypeError)
    @app.exception_handler(AssetNotFoundError)
    @app.exception_handler(KeyError)
    async def not_found_handler(request, exc):

        return JSONResponse(

            status_code=404,

            content={
                "detail": str(exc)
            },
        )

    @app.exception_handler(RobotCommandError)
    @app.exception_handler(ValueError)
    async def invalid_command_handler(request, exc):

        return JSONResponse(

            status_code=422,

            content={
                "detail": str(exc)
            },
        )

    # -------------------------------------------------
    # Common response builders
    # -------------------------------------------------

    def simulation_status():

        stats = engine.get_statistics()

        return {

            "status": engine.status.value,

            "mode": engine.mode.value,

            "statistics": to_jsonable(stats),

            "model": to_jsonable(
                engine.get_model_info()
            ),

            "robot_names": list(
                engine.robot_names
            ),
        }

    def robot_state(name: str):

        robot = engine.get_robot(name)

        return {

            "name": name,

            "source": "simulation",

            "received_at": time(),

            "state": to_jsonable(
                robot.get_state()
            ),
        }

    def all_robot_states():

        return {

            "type": "robot_states",

            "source": "simulation",

            "timestamp": time(),

            "robots": {

                name: robot_state(name)

                for name in engine.robot_names
            },
        }

    def telemetry():

        return {

            "type": "telemetry",

            "timestamp": time(),

            "status": engine.status.value,

            "mode": engine.mode.value,

            "statistics": to_jsonable(
                engine.get_statistics()
            ),
        }

    # -------------------------------------------------
    # Health and capabilities
    # -------------------------------------------------

    @app.get("/")
    def root():

        return {

            "name": "RobotSim",

            "api_version": 1,

            "documentation": "/docs",
        }

    @app.get(f"{API_PREFIX}/health")
    def health():

        return {

            "status": "ok",

            "service": "robotsim",

            "protocol_version": PROTOCOL_VERSION,
        }

    @app.get(f"{API_PREFIX}/capabilities")
    def capabilities():

        return {

            "api_version": 1,

            "protocol_version": PROTOCOL_VERSION,

            "coordinate_system": {

                "handedness": "right",

                "up_axis": "z",

                "quaternion_order": "xyzw",

                "length_unit": "metre",

                "angle_unit": "radian",
            },

            "simulation_modes": [

                "realtime",

                "accelerated",

                "fixed_step",
            ],

            "state_sources": [
                "simulation"
            ],

            "control_modes": [

                "joint_position",

                "actuator_control",
            ],

            "transports": [

                "rest",

                "websocket",
            ],

            "kinematics": {

                "forward_kinematics": True,

                "analytical_jacobian": True,

                "inverse_kinematics": True,

                "tool_offsets": True,

                "reference_frames": True,

                "collision_aware_ik": False,

                "transport": "rest",

                "modifies_simulation": False,
            },

            "hardware_control": False,

            "physical_mirroring": False,

            "runtime_scene_editing": False,
        }

    # -------------------------------------------------
    # Simulation lifecycle
    # -------------------------------------------------

    @app.get(f"{API_PREFIX}/simulation")
    def get_simulation():

        return simulation_status()

    @app.post(f"{API_PREFIX}/simulation/start")
    def start_simulation():

        with manager.manual():
            engine.start()

        return simulation_status()

    @app.post(f"{API_PREFIX}/simulation/pause")
    def pause_simulation():

        with manager.lock:
            engine.pause()
            for token in list(manager.sessions):
                manager.release(token)

        return simulation_status()

    @app.post(f"{API_PREFIX}/simulation/resume")
    def resume_simulation():

        with manager.manual():
            engine.resume()

        return simulation_status()

    @app.post(f"{API_PREFIX}/simulation/stop")
    def stop_simulation():

        with manager.lock:
            engine.stop()
            for token in list(manager.sessions):
                manager.release(token)

        return simulation_status()

    @app.post(f"{API_PREFIX}/simulation/reset")
    def reset_simulation():

        with manager.manual():
            engine.reset()

        return simulation_status()

    @app.post(f"{API_PREFIX}/simulation/step")
    def step_simulation(request: StepRequest):

        with manager.manual():
            engine.step(request.steps)

        return simulation_status()

    @app.post(f"{API_PREFIX}/simulation/mode")
    def set_simulation_mode(request: ModeRequest):

        with manager.manual():
            engine.set_mode(
                SimulationMode(request.mode)
            )

        return simulation_status()

    @app.post(f"{API_PREFIX}/simulation/speed")
    def set_simulation_speed(request: SpeedRequest):

        with manager.manual():
            engine.set_realtime_factor(
                request.factor
            )

        return simulation_status()

    # -------------------------------------------------
    # Scene and entities
    # -------------------------------------------------

    @app.get(f"{API_PREFIX}/scene")
    def get_scene():

        scene = engine.scene

        return {

            "name": scene.name,

            "revision": engine.get_scene_revision(),

            "entity_count": scene.entity_count,

            "entities": to_jsonable(
                scene.entities
            ),

            "robot_names": list(
                engine.robot_names
            ),
        }

    @app.get(f"{API_PREFIX}/scene/entities")
    def get_entities():

        return to_jsonable(
            engine.scene.entities
        )

    @app.get(
        f"{API_PREFIX}/scene/entities/{{name}}"
    )
    def get_entity(name: str):

        entity = engine.scene.get_entity(name)

        return to_jsonable(entity)

    @app.get(
        f"{API_PREFIX}/scene/entities/{{name}}/pose"
    )
    def get_entity_pose(name: str):

        return to_jsonable(
            engine.get_entity_pose(name)
        )

    # -------------------------------------------------
    # Robot metadata and state
    # -------------------------------------------------

    @app.get(f"{API_PREFIX}/robots")
    def get_robots():

        return [

            {

                "name": name,

                "joint_names": list(
                    engine.get_robot(name).joint_names
                ),

                "actuator_names": list(
                    engine.get_robot(name).actuator_names
                ),

                "controllable_joint_names": list(
                    engine.get_robot(name)
                    .controllable_joint_names
                ),
            }

            for name in engine.robot_names
        ]

    @app.get(f"{API_PREFIX}/robots/{{name}}")
    def get_robot(name: str):

        robot = engine.get_robot(name)

        return {

            "name": name,

            "source": "simulation",

            "metadata": to_jsonable(
                robot.metadata
            ),

            "controllable_joint_names": list(
                robot.controllable_joint_names
            ),
        }

    @app.get(
        f"{API_PREFIX}/robots/{{name}}/state"
    )
    def get_robot_state(name: str):

        return robot_state(name)

    # -------------------------------------------------
    # Robot commands
    # -------------------------------------------------

    @app.post(
        f"{API_PREFIX}/robots/{{name}}/joints"
    )
    def set_joint_positions(
        name: str,
        request: JointPositionRequest,
    ):

        robot = engine.get_robot(name)

        with manager.manual(name):
            robot.set_joint_positions(
                request.positions
            )

        return {

            "accepted": True,

            "robot": name,

            "command": "joint_position",

            "positions": request.positions,
        }

    @app.post(
        f"{API_PREFIX}/robots/{{name}}/actuators"
    )
    def set_actuator_controls(
        name: str,
        request: ActuatorControlRequest,
    ):

        robot = engine.get_robot(name)

        with manager.manual(name):
            robot.set_actuator_controls(
                request.controls
            )

        return {

            "accepted": True,

            "robot": name,

            "command": "actuator_control",

            "controls": request.controls,
        }

    @app.post(
        f"{API_PREFIX}/robots/{{name}}/hold"
    )
    def hold_robot(name: str):

        robot = engine.get_robot(name)

        with manager.manual(name):
            robot.hold_position()

        return {

            "accepted": True,

            "robot": name,

            "command": "hold",
        }

    # -------------------------------------------------
    # Rendering metadata
    # -------------------------------------------------

    @app.get(f"{API_PREFIX}/rendering/metadata")
    def get_rendering_metadata():

        metadata = engine.get_rendering_metadata()

        result = to_jsonable(metadata)

        result["scene_revision"] = (
            engine.get_scene_revision()
        )

        result["resolved_materials"] = {

            str(geometry.id): to_jsonable(
                resolve_material(
                    geometry,
                    metadata,
                )
            )

            for geometry in metadata.geometries
        }

        return result

    @app.get(f"{API_PREFIX}/rendering/manifest")
    def get_asset_manifest():

        manifest = engine.get_asset_manifest()

        result = to_jsonable(manifest)

        result.update({

            "scene_revision": (
                engine.get_scene_revision()
            ),

            "reference_count": (
                manifest.reference_count
            ),

            "unique_asset_count": (
                manifest.unique_asset_count
            ),

            "total_byte_count": (
                manifest.total_byte_count
            ),

            "unique_byte_count": (
                manifest.unique_byte_count
            ),
        })

        return result

    @app.get(
        f"{API_PREFIX}/rendering/assets/{{content_hash}}"
    )
    def get_asset_description(
        content_hash: str,
    ):

        asset = engine.get_rendering_asset(
            content_hash
        )

        return describe_asset(
            asset,
            content_hash,
        )

    @app.get(
        f"{API_PREFIX}/rendering/assets/{{content_hash}}/{{array_name}}"
    )
    def get_asset_array(
        content_hash: str,
        array_name: str,
    ):

        asset = engine.get_rendering_asset(
            content_hash
        )

        arrays = get_asset_arrays(asset)

        if array_name not in arrays:

            raise HTTPException(
                status_code=404,
                detail=f"Unknown asset array: {array_name}",
            )

        array = arrays[array_name]

        return Response(
            content=array.data,
            media_type="application/octet-stream",
            headers={
                "Cache-Control": (
                    "public, max-age=31536000, immutable"
                ),
                "ETag": (
                    f'"{content_hash}-{array_name}"'
                ),
            },
        )

    @app.get(f"{API_PREFIX}/rendering/cache")
    def get_asset_cache():

        return to_jsonable(
            engine.get_asset_cache_statistics()
        )

    @app.get(f"{API_PREFIX}/rendering/snapshot")
    def get_rendering_snapshot():

        return to_jsonable(
            engine.get_rendering_snapshot()
        )

    @app.get(
        f"{API_PREFIX}/rendering/snapshot/binary"
    )
    def get_binary_snapshot():

        snapshot = engine.get_rendering_snapshot()

        return Response(

            content=encode_rendering_frame(snapshot),

            media_type="application/octet-stream",

            headers={
                "Cache-Control": "no-store"
            },
        )

    # -------------------------------------------------
    # WebSocket streaming
    # -------------------------------------------------

    async def stream(
        websocket: WebSocket,
        producer,
        rate: float,
        *,
        binary: bool = False,
    ):

        origin = websocket.headers.get("origin")

        if origin and origin not in allowed_origins:

            await websocket.close(code=1008)

            return

        await websocket.accept()

        interval = 1.0 / rate

        try:

            while True:

                started = monotonic()

                payload = await asyncio.to_thread(
                    producer
                )

                if binary:

                    await asyncio.wait_for(

                        websocket.send_bytes(payload),

                        timeout=5.0,
                    )

                else:

                    await asyncio.wait_for(

                        websocket.send_json(payload),

                        timeout=5.0,
                    )

                elapsed = monotonic() - started

                await asyncio.sleep(
                    max(0.0, interval - elapsed)
                )

        except WebSocketDisconnect:

            return

        except (RuntimeError, OSError):

            return

        except asyncio.TimeoutError:

            try:

                await websocket.close(code=1013)

            except (RuntimeError, OSError):

                pass

    def rendering_frame():

        snapshot = engine.get_rendering_snapshot()

        return encode_rendering_frame(snapshot)

    @app.websocket(f"{WS_PREFIX}/rendering")
    async def rendering_stream(

        websocket: WebSocket,

        rate: float = Query(
            default=60.0,
            ge=1.0,
            le=120.0,
        ),
    ):

        await stream(

            websocket,

            rendering_frame,

            rate,

            binary=True,
        )

    @app.websocket(f"{WS_PREFIX}/state")
    async def state_stream(

        websocket: WebSocket,

        rate: float = Query(
            default=30.0,
            ge=1.0,
            le=120.0,
        ),
    ):

        await stream(

            websocket,

            all_robot_states,

            rate,
        )

    @app.websocket(f"{WS_PREFIX}/telemetry")
    async def telemetry_stream(

        websocket: WebSocket,

        rate: float = Query(
            default=10.0,
            ge=1.0,
            le=60.0,
        ),
    ):

        await stream(

            websocket,

            telemetry,

            rate,
        )

    return app
