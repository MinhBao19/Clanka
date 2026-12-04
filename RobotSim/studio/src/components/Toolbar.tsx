import {

    Network,
    FlaskConical,
    Play,

    Pause,

    Square,

    RotateCcw,

    StepForward,

    Grid3X3,

    Axis3D,

    Box,

} from "lucide-react";

import type {

    SimulationInfo,

    SimulationMode,

} from "../types/robotsim";


interface ToolbarProps {
    connectTab: "network" | "lab" | null;
    onConnectTab: (tab: "network" | "lab") => void;

    simulation: SimulationInfo | null;

    busy: boolean;

    speed: number;

    showGrid: boolean;

    showAxes: boolean;

    showCollision: boolean;

    onRun: () => void;

    onPause: () => void;

    onStop: () => void;

    onReset: () => void;

    onStep: () => void;

    onMode: (mode: SimulationMode) => void;

    onSpeed: (speed: number) => void;

    onGrid: () => void;

    onAxes: () => void;

    onCollision: () => void;
}


export default function Toolbar(props: ToolbarProps) {

    const status = props.simulation?.status;

    const disabled =

        !props.simulation || props.busy;

    const running = status === "running";

    return (

        <div className="toolbar">
            <button

                className="primary"

                disabled={disabled || running}

                onClick={props.onRun}
            >

                <Play size={15} />

                Run

            </button>

            <button

                disabled={disabled || !running}

                onClick={props.onPause}
            >

                <Pause size={15} />

                Pause

            </button>

            <button

                disabled={disabled}

                onClick={props.onStop}
            >

                <Square size={14} />

                Stop

            </button>

            <button

                disabled={disabled}

                onClick={props.onReset}
            >

                <RotateCcw size={15} />

                Reset

            </button>

            <button

                disabled={disabled || running}

                onClick={props.onStep}
            >

                <StepForward size={15} />

                Step

            </button>

            <span className="toolbar-divider" />

            <select

                disabled={disabled || running}

                value={props.simulation?.mode ?? "realtime"}

                onChange={event => props.onMode(

                    event.target.value as SimulationMode,
                )}
            >

                <option value="realtime">

                    Realtime

                </option>

                <option value="accelerated">

                    Accelerated

                </option>

                <option value="fixed_step">

                    Fixed step

                </option>

            </select>

            <select

                disabled={disabled}

                value={props.speed}

                onChange={event => props.onSpeed(

                    Number(event.target.value),
                )}
            >

                {[0.1, 0.25, 0.5, 1, 2, 5, 10].map(speed => (

                    <option key={speed} value={speed}>

                        {speed}x

                    </option>
                ))}

            </select>

            <div className="toolbar-spacer" />
            <button className={props.connectTab === "network" ? "active" : ""} aria-pressed={props.connectTab === "network"} onClick={() => props.onConnectTab("network")}><Network size={15}/> Connectivity</button>
            <button className={props.connectTab === "lab" ? "active" : ""} aria-pressed={props.connectTab === "lab"} onClick={() => props.onConnectTab("lab")}><FlaskConical size={15}/> Emulator lab</button>

        </div>
    );
}
