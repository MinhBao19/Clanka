"""Bounded live acquisition and grouped row/column Rerun publishing."""
from collections import deque
from dataclasses import dataclass
import math
from struct import Struct
import threading
import time
from uuid import UUID

import numpy as np
import requests
import rerun as rr


HEADER = Struct('<4sHH16sQdI')


@dataclass
class Sample:
    value: object
    captured_ns: int
    captured_at: float


class LatestSlot:
    """A slow consumer never forces the arm to replay queued old poses."""
    def __init__(self):
        self._lock = threading.Lock()
        self._sample = None
        self.overwritten = 0

    def put(self, sample):
        with self._lock:
            self.overwritten += self._sample is not None
            self._sample = sample

    def take(self):
        with self._lock:
            sample, self._sample = self._sample, None
            return sample


def decode_frame(payload):
    if len(payload) < HEADER.size:
        raise ValueError('Incomplete RobotSim rendering header')
    magic, version, kind, revision, step, sim_time, count = HEADER.unpack_from(payload)
    if (magic, version, kind) != (b'RSIM', 1, 1):
        raise ValueError('Unsupported RobotSim rendering protocol')
    if len(payload) != HEADER.size + count * 7 * 4:
        raise ValueError('Invalid RobotSim rendering payload length')
    transforms = np.frombuffer(payload, dtype='<f4', offset=HEADER.size).reshape(count, 7)
    if not math.isfinite(sim_time) or sim_time < 0 or not np.isfinite(transforms).all():
        raise ValueError('Non-finite RobotSim rendering data')
    return dict(revision=UUID(bytes=revision).hex, step=step,
                sim_time=sim_time, transforms=transforms)


class Reader:
    def __init__(self, url, fetch, rate, wake):
        self.url, self.fetch, self.rate, self.wake = url, fetch, rate, wake
        self.slot = LatestSlot()
        self.stop_event = threading.Event()
        self.fetch_ms = deque(maxlen=256)
        self.last_good = time.monotonic()
        self.error = None
        self.fatal = None
        self.count = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        with requests.Session() as session:
            # Avoid proxy environment settings for a local simulator.
            session.trust_env = False
            while not self.stop_event.is_set():
                started = time.monotonic()
                captured_ns = time.time_ns()
                try:
                    value = self.fetch(session, self.url)
                    ready = time.monotonic()
                    self.fetch_ms.append((ready - started) * 1000)
                    self.last_good, self.error = ready, None
                    self.count += 1
                    self.slot.put(Sample(value, captured_ns, started))
                    self.wake.set()
                except requests.RequestException as err:
                    self.error = str(err)
                except (ValueError, KeyError) as err:
                    self.fatal = err
                    self.wake.set()
                    return
                # Never issue catch-up bursts after a slow request.
                self.stop_event.wait(max(0, 1 / self.rate - (time.monotonic() - started)))

    def check(self):
        if self.fatal:
            raise RuntimeError(str(self.fatal)) from self.fatal
        if self.error and time.monotonic() - self.last_good > 5:
            raise RuntimeError(f'RobotSim stream unavailable: {self.error}')


def fetch_render(session, url):
    response = session.get(url + '/api/v1/rendering/snapshot/binary', timeout=(0.3, 1))
    response.raise_for_status()
    return decode_frame(response.content)


def telemetry_fetcher(robot_names):
    def fetch(session, url):
        robots = {}
        for name in robot_names:
            response = session.get(url + f'/api/v1/robots/{name}/state', timeout=(0.3, 1))
            response.raise_for_status()
            robots[name] = response.json()['state']
        return robots
    return fetch


def scalar_group(state, group, field):
    if not group:
        value = float(state[field])
        if not math.isfinite(value):
            raise ValueError(f'Non-finite telemetry: {field}')
        return [field], [value]
    names, values = [], []
    for name, item in sorted(state[group].items()):
        value = np.asarray(item[field], dtype=np.float64).reshape(-1)
        if not np.isfinite(value).all():
            raise ValueError(f'Non-finite telemetry: {name}/{field}')
        names.extend([name] if len(value) == 1 else
                     [f'{name}[{i}]' for i in range(len(value))])
        values.extend(value)
    return names, values


def indexes(samples, sim_times):
    # send_columns does not inherit log_time or the thread-local time context.
    return [
        rr.TimeColumn('log_time', timestamp=np.array(
            [s.captured_ns for s in samples], dtype='datetime64[ns]')),
        rr.TimeColumn('sim_time', duration=np.rint(
            np.asarray(sim_times) * 1e9).astype('timedelta64[ns]')),
    ]


class BatchPublisher:
    def __init__(self, body_ids, initial_states, revision, *, max_batch=4, max_age=0.25,
                 flush_hook=None, log_api='columns'):
        self.body_ids = sorted(body_ids)
        self.revision = revision
        self.max_batch, self.max_age = max_batch, max_age
        self.render = deque(maxlen=max_batch)
        self.telemetry = deque(maxlen=max_batch)
        self.last_pose = {}
        self.last_frame = None
        self.columns_sent = 0
        self.expired = 0
        self.publish_ms = deque(maxlen=256)
        self.sample_age_ms = deque(maxlen=256)
        self.flush_hook = flush_hook
        self.log_api = log_api
        self.layouts = {}
        for robot, state in initial_states.items():
            for group, field in (('joints', 'position'), ('joints', 'velocity'),
                                 ('actuators', 'force'), ('actuators', 'control')):
                names, _ = scalar_group(state, group, field)
                path = f'telemetry/{robot}/{group}/{field}'
                self.layouts[robot, group, field] = names
                rr.log(path, rr.SeriesLines(names=names), static=True)
            if 'contact_count' in state:
                self.layouts[robot, '', 'contact_count'] = ['contact_count']
                rr.log(f'telemetry/{robot}/contact_count',
                       rr.SeriesLines(names=['contact_count']), static=True)

    def add_render(self, sample):
        frame = sample.value
        if frame['revision'] != self.revision:
            raise RuntimeError('Scene changed. Restart the Rerun bridge.')
        key = frame['step'], frame['sim_time']
        if key == self.last_frame:
            return
        if self.last_frame and key[1] < self.last_frame[1]:
            self.flush()
            self.last_pose.clear()
        self.last_frame = key
        self.render.append(sample)

    def add_telemetry(self, sample):
        self.telemetry.append(sample)

    def _fresh(self, samples):
        now = time.monotonic()
        fresh = [s for s in samples if now - s.captured_at <= self.max_age]
        self.expired += len(samples) - len(fresh)
        return fresh

    def flush(self):
        started = time.monotonic()
        render, telemetry = self._fresh(self.render), self._fresh(self.telemetry)
        self.render.clear()
        self.telemetry.clear()
        for body_id in self.body_ids:
            selected, poses = [], []
            previous = self.last_pose.get(body_id)
            for sample in render:
                pose = sample.value['transforms'][body_id]
                if previous is None or not np.array_equal(pose, previous):
                    selected.append(sample)
                    poses.append(pose)
                    previous = pose
            if poses:
                transforms = np.asarray(poses)
                path = f'world/bodies/{body_id}'
                if self.log_api == 'columns':
                    rr.send_columns(
                        path, indexes=indexes(selected, [s.value['sim_time'] for s in selected]),
                        columns=rr.Transform3D.columns(
                            translation=transforms[:, :3], quaternion=transforms[:, 3:]),
                    )
                else:
                    for sample, pose in zip(selected, transforms):
                        set_sample_time(sample, sample.value['sim_time'])
                        rr.log(path, rr.Transform3D(
                            translation=pose[:3], rotation=rr.Quaternion(xyzw=pose[3:])))
                self.last_pose[body_id] = previous.copy()
                self.columns_sent += 1
        for (robot, group, field), names in self.layouts.items():
            selected = [s for s in telemetry if robot in s.value]
            if not selected or not names:
                continue
            rows = []
            for sample in selected:
                layout, values = scalar_group(sample.value[robot], group, field)
                if layout != names:
                    raise RuntimeError('Robot telemetry schema changed. Restart the bridge.')
                rows.append(values)
            path = f'telemetry/{robot}/{group}/{field}' if group else f'telemetry/{robot}/{field}'
            if self.log_api == 'columns':
                rr.send_columns(
                    path, indexes=indexes(selected, [s.value[robot]['time'] for s in selected]),
                    columns=rr.Scalars.columns(scalars=np.asarray(rows).reshape(-1)).partition(
                        [len(names)] * len(selected)),
                )
            else:
                for sample, row in zip(selected, rows):
                    set_sample_time(sample, sample.value[robot]['time'])
                    rr.log(path, rr.Scalars(row))
            self.columns_sent += 1
        if (render or telemetry) and self.flush_hook is not None:
            # Bound in-flight SDK work too. A disconnected or overloaded sink
            # must not silently build a minutes-long motion replay queue.
            self.flush_hook()
        finished = time.monotonic()
        self.publish_ms.append((finished - started) * 1000)
        self.sample_age_ms.extend((finished - s.captured_at) * 1000 for s in render)


def set_sample_time(sample, sim_time):
    rr.set_time('log_time', timestamp=np.datetime64(sample.captured_ns, 'ns'))
    rr.set_time('sim_time', duration=sim_time)


def stream(args, body_ids, initial_states, revision, *, perception=None):
    wake = threading.Event()
    readers = [Reader(args.url, fetch_render, args.rate, wake),
               Reader(args.url, telemetry_fetcher(list(initial_states)), args.telemetry_rate, wake)]
    recording = rr.get_global_data_recording()
    publisher = BatchPublisher(
        body_ids, initial_states, revision,
        max_batch=args.batch_size, max_age=args.max_sample_age,
        flush_hook=(lambda: recording.flush(timeout_sec=0.25)) if recording else None,
        log_api=args.log_api,
    )
    for reader in readers:
        reader.start()
    started = last_stats = time.monotonic()
    deadline = started + args.batch_ms / 1000
    overlay = None
    sim_time = None
    if perception is not None:
        from tools.digital_twin.perception_overlay import PerceptionOverlay

        overlay = PerceptionOverlay()
    try:
        while not args.duration or time.monotonic() - started < args.duration:
            wake.wait(max(0, deadline - time.monotonic()))
            wake.clear()
            for reader in readers:
                reader.check()
            render, telemetry = [r.slot.take() for r in readers]
            if render:
                publisher.add_render(render)
                sim_time = render.value["sim_time"]
            if telemetry:
                publisher.add_telemetry(telemetry)
            now = time.monotonic()
            if (now >= deadline or len(publisher.render) >= args.batch_size
                    or len(publisher.telemetry) >= args.batch_size):
                publisher.flush()
                deadline = time.monotonic() + args.batch_ms / 1000
                if overlay is not None and sim_time is not None:
                    rr.set_time("sim_time", duration=sim_time)
                    rr.set_time("log_time", timestamp=np.datetime64(time.time_ns(), "ns"))
                    overlay.update(rr.log, perception.snapshot())
            if now - last_stats >= args.stats_every:
                def p95(values):
                    return float(np.percentile(list(values), 95)) if values else 0
                print(f'Live stats: render={readers[0].count} telemetry={readers[1].count} '
                      f'coalesced={sum(r.slot.overwritten for r in readers)} '
                      f'expired={publisher.expired} '
                      f'fetch_p95={p95(readers[0].fetch_ms):.1f}ms '
                      f'publish_p95={p95(publisher.publish_ms):.1f}ms '
                      f'render_age_p95={p95(publisher.sample_age_ms):.1f}ms', flush=True)
                last_stats = now
    finally:
        for reader in readers:
            reader.stop_event.set()
        for reader in readers:
            reader.thread.join(timeout=2)
        publisher.flush()
        if overlay is not None and sim_time is not None:
            rr.set_time("sim_time", duration=sim_time)
            rr.set_time("log_time", timestamp=np.datetime64(time.time_ns(), "ns"))
            overlay.close(rr.log)
