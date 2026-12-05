"""Show measured Baxter arm positions in the stock Rerun viewer."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
from http.client import HTTPException
from math import isfinite
from time import monotonic, sleep, time_ns

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from motion.kinematics import BaxterKinematics, SIDES
from motion.rerun_export import (
    APPLICATION_ID,
    ARM_PALETTE,
    LIVE_HISTORY_S,
    ROBOT_TRANSFORMS_PATH,
    TIMELINE as CONTROLLER_TIMELINE,
    _robot_transform_columns,
    _static_robot,
)

from .http_util import call, token
from .perception_overlay import DEFAULT_SCENE_URL, STATUS_PATH, PerceptionOverlay, PerceptionPoller


TIMELINE = "baxter_feedback"
STATUS = "metadata/controller"
TELEMETRY = "telemetry/baxter"
MAX_AGE = 0.3
POLL_INTERVAL = 0.05


def _read_feedback(agent, secret):
    started = monotonic()
    state = call(agent, "/state", secret)
    if not isinstance(state, dict):
        raise ValueError("Invalid Baxter feedback response")
    age = state.get("feedback_age")
    if (type(age) not in (int, float) or not isfinite(age) or age < 0
            or age + (monotonic() - started) >= MAX_AGE):
        raise ValueError("Waiting for fresh Baxter joint feedback")
    instance, sequence = state.get("instance"), state.get("sequence")
    if not isinstance(instance, str) or not instance or type(sequence) is not int or sequence < 1:
        raise ValueError("Invalid Baxter feedback sequence")
    grippers = {}
    entries = state.get("grippers")
    if isinstance(entries, dict):
        for side in SIDES:
            grip = entries.get(side)
            if isinstance(grip, dict):
                opening = grip.get("opening")
                if type(opening) in (int, float) and 0 <= opening <= 1:
                    grippers[side] = opening
    return (instance, sequence), state.get("positions"), grippers


def _configure_view(recording, model, *, layout=False, perception=False):
    recording.send_recording_name("Baxter hardware feedback")
    recording.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True, strict=True)
    for side, names in model.joint_names_by_arm.items():
        recording.log(f"{TELEMETRY}/{side}/positions", rr.SeriesLines(names=names, colors=ARM_PALETTE),
                      static=True, strict=True)
        recording.log(f"{TELEMETRY}/{side}/gripper_open", rr.SeriesLines(names=[side.title()]),
                      static=True, strict=True)
    if not layout:
        return

    start = rrb.TimeRangeBoundary.cursor_relative(seconds=-LIVE_HISTORY_S)
    end = rrb.TimeRangeBoundary.cursor_relative()
    time_ranges = rrb.VisibleTimeRanges(timeline=TIMELINE, start=start, end=end)
    axis_x = rrb.TimeAxis(view_range=rrb.TimeRange(start, end))

    def plot(name, paths, limits):
        return rrb.TimeSeriesView(name=name, origin=f"/{TELEMETRY}", contents=paths, axis_x=axis_x,
                                  axis_y=rrb.ScalarAxis(range=limits, zoom_lock=True), time_ranges=time_ranges)

    limits = [model.mj_model.joint(name).range for names in model.joint_names_by_arm.values() for name in names]
    angle_limits = (min(low for low, _ in limits), max(high for _, high in limits))
    recording.send_blueprint(rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                name="Physical Baxter arm pose", origin="/world",
                background=rrb.Background(kind=rrb.components.BackgroundKind.GradientDark),
            ),
            rrb.Vertical(
                rrb.TextDocumentView(
                    name="Feedback status", origin="/metadata",
                    contents=[f"/{STATUS}", f"/{STATUS_PATH}"] if perception else [f"/{STATUS}"],
                ),
                *(plot(f"{side.title()} arm angles (rad)", [f"/{TELEMETRY}/{side}/positions"], angle_limits)
                  for side in SIDES),
                plot("Measured gripper opening", [f"/{TELEMETRY}/{side}/gripper_open" for side in SIDES], (0, 1)),
                row_shares=[1, 3, 3, 2],
            ),
            column_shares=[3, 2],
        ),
        rrb.TimePanel(timeline=TIMELINE),
        auto_layout=False,
        auto_views=False,
    ), make_active=False, make_default=True)


def _pose(model, positions, grippers):
    names = model.joint_names_by_arm
    if not isinstance(positions, dict) or set(positions) != set(names["left"] + names["right"]):
        raise ValueError("Baxter feedback must contain all 14 arm joints")
    if any(type(value) not in (int, float) or not isfinite(value) for value in positions.values()):
        raise ValueError("Baxter joint feedback must contain finite numeric angles")
    angles = {side: [positions[name] for name in names[side]] for side in SIDES}
    return angles, model.links(angles["left"], angles["right"], grippers=grippers)


def _follow(recording, model, agent, secret, *, started, perception=None, overlay=None):
    last_frame = None
    last_sample_at = started
    last_status = None
    while True:
        now = monotonic()
        elapsed = now - started
        recording.set_time(TIMELINE, duration=elapsed)
        recording.set_time(CONTROLLER_TIMELINE, duration=elapsed)
        try:
            frame, positions, grippers = _read_feedback(agent, secret)
            if frame == last_frame:
                if now - last_sample_at >= MAX_AGE:
                    raise ValueError("Baxter joint feedback stopped updating")
                sample = None
            else:
                if last_frame and frame[0] == last_frame[0] and frame[1] < last_frame[1]:
                    raise ValueError("Baxter feedback arrived out of order")
                sample = _pose(model, positions, grippers)
        except (HTTPException, OSError, ValueError) as error:
            sample = None
            status = "Feedback unavailable."
            if last_frame:
                status += " Showing the last measured pose."
            status += f"\n\n{error}"
        else:
            status = "Live. Arm poses use measured joints. The head and grippers without feedback use their model defaults."

        if sample is not None:
            angles, links = sample
            if last_frame is None:
                _static_robot(recording, model, set(links))
            for side, values in angles.items():
                recording.log(f"{TELEMETRY}/{side}/positions", rr.Scalars(values), strict=True)
            for side, opening in grippers.items():
                recording.log(f"{TELEMETRY}/{side}/gripper_open", rr.Scalars(opening), strict=True)
            link_count, columns = _robot_transform_columns([links])
            elapsed_by_link = np.full(link_count, elapsed)
            recording.send_columns(
                ROBOT_TRANSFORMS_PATH,
                indexes=[
                    rr.TimeColumn(TIMELINE, duration=elapsed_by_link),
                    rr.TimeColumn(CONTROLLER_TIMELINE, duration=elapsed_by_link),
                    rr.TimeColumn("log_time", timestamp=np.full(link_count, np.datetime64(time_ns(), "ns"))),
                ],
                columns=columns, strict=True,
            )
            last_frame, last_sample_at = frame, now
        if status != last_status:
            recording.log(STATUS, rr.TextDocument(status), strict=True)
            print(status, flush=True)
            last_status = status
        if perception is not None:
            overlay.update(recording.log, perception.snapshot())
        sleep(max(0., POLL_INTERVAL - (monotonic() - now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-port", type=int, default=8766, help="Local port forwarded to the ROS agent")
    parser.add_argument("--rerun-port", type=int, default=9877, help="Local Rerun viewer port")
    parser.add_argument("--layout", action="store_true", help="Set the feedback dashboard as clanka's default layout")
    parser.add_argument("--perception-url", nargs="?", const=DEFAULT_SCENE_URL,
                        help="Overlay calibrated live workspace objects in this recording")
    parser.add_argument("--save", help="Also save the shared robot and perception recording to an .rrd file")
    args = parser.parse_args()
    try:
        secret = token()
    except ValueError as error:
        parser.error(str(error))

    model = BaxterKinematics()
    with rr.RecordingStream(
        APPLICATION_ID, batcher_config=rr.ChunkBatcherConfig(flush_tick=timedelta(milliseconds=20)),
    ) as recording:
        sinks = [rr.GrpcSink(f"rerun+http://127.0.0.1:{args.rerun_port}/proxy")]
        if args.save:
            sinks.append(rr.FileSink(args.save))
        recording.set_sinks(*sinks)
        _configure_view(recording, model, layout=args.layout, perception=bool(args.perception_url))
        started = monotonic()
        with ExitStack() as stack:
            poller = stack.enter_context(PerceptionPoller(args.perception_url)) if args.perception_url else None
            overlay = PerceptionOverlay() if poller else None
            try:
                _follow(recording, model, f"http://127.0.0.1:{args.agent_port}", secret,
                        started=started, perception=poller, overlay=overlay)
            except KeyboardInterrupt:
                elapsed = monotonic() - started
                recording.set_time(TIMELINE, duration=elapsed)
                recording.set_time(CONTROLLER_TIMELINE, duration=elapsed)
                if overlay is not None:
                    overlay.close(recording.log)
                recording.log(STATUS, rr.TextDocument("Feedback stopped."), strict=True)
            finally:
                recording.flush(timeout_sec=1)


if __name__ == "__main__":
    main()
