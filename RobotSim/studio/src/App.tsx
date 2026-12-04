import ConnectPanel from "./components/ConnectPanel";
import RobotCapabilities from "./components/RobotCapabilities";
import WorkspaceTools from "./components/WorkspaceTools";
import TelemetryRecorder from "./components/TelemetryRecorder";
import CommunicationManager from "./components/CommunicationManager";
import {

    useCallback,

    useEffect,

    useState,

} from "react";

import {

    Cpu,

    Wifi,

    WifiOff,

    X,

} from "lucide-react";

import {

    api,

    websocketURL,

} from "./api/client";

import Toolbar from "./components/Toolbar";

import SceneExplorer from "./components/SceneExplorer";

import RobotInspector from "./components/RobotInspector";

import StatusBar from "./components/StatusBar";

import Viewport from "./viewport/Viewport";

import type {

    Entity,

    RobotStateMessage,

    SceneInfo,

    SimulationInfo,

    TelemetryMessage,

} from "./types/robotsim";

import PanelDivider from "./components/PanelDivider";

import {
    CartesianWorkspaceProvider,
} from "./workspace/CartesianWorkspace";

export default function App() {
    return (
        <CartesianWorkspaceProvider>
            <RobotSimApplication />
        </CartesianWorkspaceProvider>
    );
}

function RobotSimApplication() {

    const [connectTab, setConnectTab] = useState<"network" | "lab" | null>(() => window.location.pathname === "/settings" ? "network" : window.location.pathname === "/emulator" ? "lab" : null);

    const [simulation, setSimulation] =

        useState<SimulationInfo | null>(null);

    const [scene, setScene] =

        useState<SceneInfo | null>(null);

    const [selected, setSelected] =

        useState<Entity | null>(null);

    const [robotStates, setRobotStates] =

        useState<RobotStateMessage | null>(null);

    const [telemetry, setTelemetry] =

        useState<TelemetryMessage | null>(null);

    const [connected, setConnected] = useState(false);

    const [fps, setFPS] = useState(0);

    const [busy, setBusy] = useState(false);

    const [error, setError] = useState("");

    const [speed, setSpeed] = useState(1);

    const [showGrid, setShowGrid] = useState(true);

    const [showAxes, setShowAxes] = useState(true);

    const [showCollision, setShowCollision] = useState(false);


    const reportError = useCallback((message: string) => {

        setError(message);

    }, []);

    const [leftWidth, setLeftWidth] = useState(245);

    const [rightWidth, setRightWidth] = useState(295);

    const [leftCollapsed, setLeftCollapsed] = useState(false);

    const [rightCollapsed, setRightCollapsed] = useState(false);


    useEffect(() => {

        let disposed = false;

        let timer = 0;

        async function initialise() {

            try {

                const [simulationInfo, sceneInfo] =

                    await Promise.all([

                        api.simulation(),

                        api.scene(),
                    ]);

                if (disposed) return;

                setSimulation(simulationInfo);

                setScene(sceneInfo);

                setSelected(

                    sceneInfo.entities.find(

                        entity => entity.type === "robot",

                    ) ?? null,
                );

                setError("");

            } catch (error) {

                if (disposed) return;

                setError(String(error));

                timer = window.setTimeout(

                    initialise,

                    2000,
                );
            }
        }

        void initialise();

        return () => {

            disposed = true;

            window.clearTimeout(timer);
        };

    }, []);


    useEffect(() => {

        if (!scene) return;

        let disposed = false;

        const sockets = new Set<WebSocket>();

        const timers = new Set<number>();

        function connect(

            path: string,

            handler: (data: unknown) => void,

        ) {

            if (disposed) return;

            const socket = new WebSocket(

                websocketURL(path),
            );

            sockets.add(socket);

            socket.onmessage = event => {

                if (disposed) return;

                try {

                    handler(JSON.parse(event.data));

                } catch (error) {

                    reportError(String(error));
                }
            };

            socket.onerror = () => socket.close();

            socket.onclose = () => {

                sockets.delete(socket);

                if (disposed) return;

                const timer = window.setTimeout(() => {

                    timers.delete(timer);

                    connect(path, handler);

                }, 1500);

                timers.add(timer);
            };
        }

        connect(

            "/ws/v1/state?rate=15",

            data => setRobotStates(

                data as RobotStateMessage,
            ),
        );

        connect(

            "/ws/v1/telemetry?rate=10",

            data => {

                const message = data as TelemetryMessage;

                setTelemetry(message);

                setSimulation(previous => previous

                    ? {

                        ...previous,

                        status: message.status,

                        mode: message.mode,

                        statistics: message.statistics,
                    }

                    : previous,
                );
            },
        );

        return () => {

            disposed = true;

            for (const timer of timers) {

                window.clearTimeout(timer);
            }

            for (const socket of sockets) {

                socket.close();
            }
        };

    }, [scene, reportError]);


    async function execute(

        operation: () => Promise<SimulationInfo>,

    ) {

        if (busy) return;

        setBusy(true);

        setError("");

        try {

            const result = await operation();

            setSimulation(result);

            setTelemetry(null);

        } catch (error) {

            reportError(String(error));

        } finally {

            setBusy(false);
        }
    }


    function run() {

        if (simulation?.status === "paused") {

            void execute(api.resume);

        } else {

            void execute(api.start);
        }
    }


    return (

        <div className="studio">

            <header className="app-header">

                <div className="brand">

                    <div className="brand-icon">

                        <Cpu size={22} />

                    </div>

                    <div>

                        <strong>RobotSim</strong>

                        <span> STUDIO</span>

                    </div>

                    <small className="version">

                        v0.3 ALPHA

                    </small>

                </div>

                <div className="header-right">
                    <CommunicationManager />
                    <WorkspaceTools />
                    <RobotCapabilities name={selected?.name ?? null} />
                    <TelemetryRecorder sample={telemetry} />

                    <span>

                        {scene?.name ?? "No workspace"}

                    </span>

                    <div className={

                        `connection-badge ${connected ? "online" : ""}`
                    }>

                        {connected

                            ? <Wifi size={15} />

                            : <WifiOff size={15} />
                        }

                        {connected ? "Online" : "Offline"}

                    </div>

                </div>

            </header>

            <Toolbar
                connectTab={connectTab}
                onConnectTab={tab => setConnectTab(previous => previous === tab ? null : tab)}

                simulation={simulation}

                busy={busy}

                speed={speed}

                showGrid={showGrid}

                showAxes={showAxes}

                showCollision={showCollision}

                onRun={run}

                onPause={() => void execute(api.pause)}

                onStop={() => void execute(api.stop)}

                onReset={() => void execute(api.reset)}

                onStep={() => void execute(() => api.step(1))}

                onMode={mode => void execute(

                    () => api.setMode(mode),
                )}

                onSpeed={factor => void execute(async () => {

                    const result = await api.setSpeed(factor);

                    setSpeed(factor);

                    return result;
                })}

                onGrid={() => setShowGrid(value => !value)}

                onAxes={() => setShowAxes(value => !value)}

                onCollision={() => setShowCollision(value => !value)}
            />

            {error && (

                <div className="error-banner">

                    <span>{error}</span>

                    <button onClick={() => setError("")}>

                        <X size={15} />

                    </button>

                </div>
            )}

            <main

                className={`workspace${connectTab ? " connect-open" : ""}`}

                style={{

                    gridTemplateColumns:

                        `${leftCollapsed ? 0 : leftWidth}px ` +

                        `7px minmax(0, 1fr) 7px ` +

                        `${rightCollapsed ? 0 : rightWidth}px` + (connectTab ? " var(--connect-column, minmax(280px, 340px))" : ""),
                }}
            >

                <SceneExplorer

                    scene={scene}

                    selected={selected?.name ?? null}

                    onSelect={setSelected}
                />

                <PanelDivider

                    side="left"

                    width={leftWidth}

                    onResize={width => {

                        setLeftCollapsed(false);

                        setLeftWidth(width);
                    }}

                    onToggle={() => setLeftCollapsed(value => !value)}
                />

                {scene ? (
                    <Viewport
                        scene={scene}
                        selected={selected?.name ?? null}
                        running={simulation?.status === "running"}
                        showCollision={showCollision}
                        showGrid={showGrid}
                        showAxes={showAxes}
                        onSelect={name => {
                            setSelected(
                                scene.entities.find(
                                    entity => entity.name === name,
                                ) ?? null,
                            );
                        }}
                        onFPS={setFPS}
                        onConnection={setConnected}
                    />
                ) : (
                    <div className="viewport">
                        <div className="viewport-message">
                            Connecting to RobotSim...
                        </div>
                    </div>
                )}

                <PanelDivider
                    side="right"
                    width={rightWidth}
                    onResize={width => {
                        setRightCollapsed(false);
                        setRightWidth(width);
                    }}
                    onToggle={() => setRightCollapsed(value => !value)}
                />

                <RobotInspector
                    connected={connected}
                    entity={selected}
                    state={
                        selected
                            ? robotStates?.robots[selected.name]
                            : undefined
                    }
                    onError={reportError}
                />

                {connectTab && <ConnectPanel tab={connectTab} onTab={setConnectTab} onClose={() => setConnectTab(null)} />}
            </main>

            <StatusBar

                simulation={simulation}

                telemetry={telemetry}

                connected={connected}

                fps={fps}
            />

        </div>
    );
}
