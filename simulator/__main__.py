"""Launch GUI-controlled tabletop execution and Rerun telemetry."""
import argparse
import json
import queue
import threading
import time
import uuid
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from reasoning.__main__ import load_provider_env, plan_request
from .engine import Executor


class Application:
    def __init__(self, engine, sink=None, session_path=None):
        self.engine, self.sink = engine, sink
        self.session_path=session_path
        self.step_boundary=None
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.planning = False
        self.plan_generation = 0
        self.warning = None
        self.command_latency_ms = 0.
        self.telemetry_error = None
        self.display = dict(show_labels=True, show_targets=True, show_path=True)
        self.last_published_sim_time = None
        self.frames = queue.Queue(maxsize=1)
        self.dropped_visualization_samples = 0

    def request_plan(self, command, mode):
        with self.engine.lock:
            if self.planning:
                raise ValueError('A command is already being planned')
            if self.engine.status in ('running','paused','ready'):
                raise ValueError('Finish or stop the current command first')
            if self.engine.backend.held:
                raise ValueError('An object is still held; resume the interrupted command first')
            scene=self.engine.current_scene()
            revision=self.engine.revision
            self.plan_generation+=1
            generation=self.plan_generation
            self.planning=True
            self.warning=None
        def work():
            try:
                result=plan_request(scene,command,mode)
                prepared=self.engine.prepare(result)
                with self.engine.lock:
                    if generation!=self.plan_generation:
                        return
                    if revision!=self.engine.revision:
                        raise ValueError('Scene changed while planning; please submit the command again')
                    self.engine.load(result, prepared=prepared)
            except Exception as exc:
                with self.engine.lock:
                    if generation==self.plan_generation:
                        self.warning=dict(id=uuid.uuid4().hex,message=str(exc))
            finally:
                with self.engine.lock:
                    if generation==self.plan_generation:
                        self.planning=False
                self.wake.set()
        threading.Thread(target=work,daemon=True).start()

    def publish(self):
        while not self.stop.is_set():
            try:
                snapshot = self.frames.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                self.sink.log(snapshot)
                self.last_published_sim_time = snapshot['sim_time']
                self.telemetry_error = None
            except Exception as exc:
                self.telemetry_error = str(exc)

    def loop(self):
        previous_revision=-1
        saved_boundary=None
        next_tick=time.monotonic()+.05
        while not self.stop.is_set():
            self.wake.wait(max(0,next_tick-time.monotonic()))
            self.wake.clear()
            if self.stop.is_set():
                break
            now=time.monotonic()
            with self.engine.lock:
                if now>=next_tick:
                    self.engine.tick(.05)
                    if self.step_boundary is not None and (self.engine.index!=self.step_boundary or self.engine.status!='running'):
                        self.engine.pause()
                        self.step_boundary=None
                    next_tick=now+.05  # no catch-up bursts
                boundary=(self.engine.run_id,self.engine.index,self.engine.status)
                if self.session_path and boundary!=saved_boundary:
                    try:
                        self.engine.save_session(self.session_path)
                        saved_boundary=boundary
                    except OSError as exc:
                        self.engine.stop('Session checkpoint failed: '+str(exc))
                        self.warning=dict(id=uuid.uuid4().hex,message=str(exc))
                revision=self.engine.revision
                snapshot=self.engine.snapshot() if revision!=previous_revision else None
                if snapshot is not None:
                    snapshot['display']=self.display.copy()
            if snapshot and self.sink:
                try:
                    self.frames.put_nowait(snapshot)
                except queue.Full:
                    try:self.frames.get_nowait()
                    except queue.Empty:pass
                    self.dropped_visualization_samples+=1
                    self.frames.put_nowait(snapshot)
            previous_revision=revision


def handler_for(app):
    engine = app.engine
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, value):
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/':
                data = Path(__file__).with_name('gui.html').read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == '/api/state':
                with engine.lock:
                    state=dict(**engine.snapshot(), initial=engine.current_scene(), planning=app.planning, warning=app.warning, command_latency_ms=app.command_latency_ms,
                               telemetry_error=app.telemetry_error, display=app.display.copy(),
                               last_published_sim_time=app.last_published_sim_time, dropped_visualization_samples=app.dropped_visualization_samples)
                self.respond(200,state)  # Never hold the control lock while writing to a client.
            else:
                self.respond(404, {'error':'Unknown route'})

        def do_POST(self):
            port = self.server.server_port
            if self.headers.get('Host') not in (f'127.0.0.1:{port}', f'localhost:{port}') or self.headers.get('Origin') not in (None, f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
                return self.respond(403, {'error':'Use the local GUI'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 131072 or self.headers.get_content_type() != 'application/json':
                    raise ValueError('Expected JSON up to 128 KiB')
                body = json.loads(self.rfile.read(length))
                started=time.perf_counter()
                if self.path == '/api/plan':
                    app.request_plan(body['command'],body.get('mode','offline'))
                    return self.respond(202, {'accepted':True,'planning':True})
                else:
                    with engine.lock:
                        if self.path == '/api/play':
                            app.step_boundary=None
                            engine.play()
                        elif self.path == '/api/pause':
                            engine.pause()
                        elif self.path == '/api/step':
                            engine.play()
                            app.step_boundary=engine.index
                        elif self.path == '/api/stop':
                            app.plan_generation+=1
                            app.planning=False
                            engine.stop()
                        elif self.path in ('/api/reset','/api/scene'):
                            raise ValueError('Reset is disabled. Completed actions and the current scene are retained')
                        elif self.path == '/api/display':
                            if not isinstance(body, dict) or not body or set(body) - set(app.display) or any(type(v) is not bool for v in body.values()):
                                raise ValueError('Display settings must be known boolean fields')
                            app.display.update(body)
                            engine.event('display_changed', display=app.display.copy())
                        elif self.path == '/api/fault':
                            if body.get('fault') not in ('none', 'stall', 'drop'):
                                raise ValueError('Unknown fault')
                            engine.fault = body['fault']
                            engine.event('fault_selected', fault=engine.fault)
                        else:
                            return self.respond(404, {'error':'Unknown route'})
                        engine.revision += 1
                app.command_latency_ms=(time.perf_counter()-started)*1000
                app.wake.set()
                self.respond(200, {'accepted':True,'command_latency_ms':app.command_latency_ms})
            except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                self.respond(409, {'error':str(exc)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('baxter','tool'), default='baxter', help='Baxter IK playback (default) or explicit legacy tool-only mode')
    parser.add_argument('--arm', choices=('left','right'), default='right')
    parser.add_argument('--port', type=int, default=8768)
    parser.add_argument('--scene', type=Path, default=Path('reasoning/demo_scene.json'))
    parser.add_argument('--output', default='recordings/tabletop')
    parser.add_argument('--connect', help='Existing Rerun gRPC URL')
    parser.add_argument('--save', help='Record Rerun .rrd instead of spawning viewer')
    parser.add_argument('--no-rerun', action='store_true', help='Explicitly disable telemetry for headless tests')
    args = parser.parse_args()
    load_provider_env()
    import fcntl
    session_directory=Path(args.output)
    session_directory.mkdir(parents=True,exist_ok=True)
    session_lock=(session_directory/'session.lock').open('a')
    try:
        fcntl.flock(session_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another simulator owns this persistent session; use its control panel')
    sink = None
    scene = json.loads(args.scene.read_text())
    if args.backend == 'baxter':
        from .baxter import BaxterExecutor
        engine = BaxterExecutor(scene, args.output, args.arm)
    else:
        engine = Executor(scene, args.output)
    session_path=Path(args.output)/'session-state.json'
    if session_path.exists():
        engine.restore_session(session_path)
    if not args.no_rerun:
        from .telemetry import RerunSink
        sink = RerunSink(args.connect, args.save)
    app = Application(engine, sink, session_path)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(app))
    thread = threading.Thread(target=app.loop, daemon=True)
    publisher = threading.Thread(target=app.publish, daemon=True) if sink else None
    thread.start()
    if publisher:
        publisher.start()
    print(f'Tabletop execution GUI: http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever(poll_interval=.1)
    except KeyboardInterrupt:
        pass
    finally:
        app.stop.set()
        app.wake.set()
        thread.join(timeout=3)
        with engine.lock:
            app.plan_generation+=1
            app.planning=False
            engine.stop('Server closed')
            engine.save_session(session_path)
        server.server_close()
        if publisher:
            publisher.join(timeout=3)
        if sink and not publisher.is_alive():
            # Preserve the terminal state even if it superseded a pending frame.
            sink.log(dict(**engine.snapshot(), display=app.display.copy()))
            sink.close()


if __name__ == '__main__':
    main()
