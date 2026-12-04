import {

    useEffect,

    useRef,

    useState,

} from "react";

import { useCartesianWorkspace } from "../workspace/CartesianWorkspace";

import { ViewportEngine } from "./ViewportEngine";

import ViewportToolbar from "../components/ViewportToolbar";

import {

    loadViewportSettings,

    saveViewportSettings,

} from "./settings";

import type {

    ViewportSettings,

} from "./settings";

import type {

    SceneInfo,

} from "../types/robotsim";


interface ViewportProps {

    scene: SceneInfo;

    selected: string | null;

    running: boolean;

    showCollision: boolean;

    showGrid: boolean;

    showAxes: boolean;

    onSelect: (name: string | null) => void;

    onFPS: (fps: number) => void;

    onConnection: (connected: boolean) => void;
}


export default function Viewport({

    scene,

    selected,

    running,

    showCollision,

    showGrid,

    showAxes,

    onSelect,

    onFPS,

    onConnection,

}: ViewportProps) {

    const { workspace, update } = useCartesianWorkspace();

    const containerRef = useRef<HTMLDivElement>(null);

    const engineRef = useRef<ViewportEngine | null>(null);

    const callbacksRef = useRef({

        onSelect,

        onFPS,

        onConnection,
    });

    callbacksRef.current = {

        onSelect,

        onFPS,

        onConnection,
    };

    const [settings, setSettings] = useState(

        loadViewportSettings,
    );

    const settingsRef = useRef(settings);

    settingsRef.current = settings;

    const [message, setMessage] = useState(

        "Initialising viewport...",
    );

    const [error, setError] = useState("");


    useEffect(() => {

        const container = containerRef.current;

        if (!container) return;

        let engine: ViewportEngine;

        try {

            engine = new ViewportEngine(

                container,

                settingsRef.current,

                {

                    onFPS: fps => callbacksRef.current.onFPS(fps),

                    onConnection: connected =>

                        callbacksRef.current.onConnection(connected),

                    onMessage: setMessage,

                    onError: setError,

                    onSelect: name => callbacksRef.current.onSelect(name),
                    onCartesianPatch: (name, patch) => update(name, patch),
                },
            );

        } catch (error) {

            setError(String(error));

            return;
        }

        engineRef.current = engine;

        void engine.initialise(scene);

        return () => {

            engine.dispose();

            engineRef.current = null;
        };

    }, [scene]);


    useEffect(() => {

        engineRef.current?.select(selected);

    }, [selected, scene]);


    useEffect(() => {

        engineRef.current?.setRunning(running);

    }, [running, scene]);


    useEffect(() => {

        setSettings(previous => ({

            ...previous,

            showGrid,
        }));

    }, [showGrid]);


    useEffect(() => {

        setSettings(previous => ({

            ...previous,

            showAxes,
        }));

    }, [showAxes]);


    useEffect(() => {

        setSettings(previous => ({

            ...previous,

            visualisation: showCollision

                ? "combined"

                : "solid",
        }));

    }, [showCollision]);


    useEffect(() => {

        engineRef.current?.setSettings(settings);

        saveViewportSettings(settings);

    }, [settings]);


    useEffect(() => {
        engineRef.current?.setCartesianWorkspace(
            workspace.active && workspace.robotName === selected ? workspace : null,
        );
    }, [workspace, selected, scene]);

    function updateSettings(settings: ViewportSettings) {

        setSettings(settings);
    }


    return (

        <div className="viewport">

            <div

                ref={containerRef}

                className="viewport-canvas"
            />

            <ViewportToolbar

                settings={settings}

                onSettings={updateSettings}

                onView={view => engineRef.current?.setView(view)}

                onFocus={() => engineRef.current?.focusSelected()}

                onFrame={() => engineRef.current?.frameWorkspace()}
            />

            {message && (

                <div className="viewport-message">

                    {message}

                </div>
            )}

            {error && (

                <div className="viewport-error">

                    {error}

                </div>
            )}

            <div className="viewport-help">

                Orbit: LMB drag · Pan: RMB drag · Zoom: Scroll ·

                Focus: F · Frame all: Home

            </div>

        </div>
    );
}
