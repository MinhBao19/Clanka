import { useState } from "react";

import {

    Focus,

    Maximize,

    Settings2,

    Grid3X3,

    Axis3D,

} from "lucide-react";

import type {

    CameraView,

    FPSLimit,

    ProjectionMode,

    ViewportSettings,

    VisualisationMode,

} from "../viewport/settings";


interface Props {

    settings: ViewportSettings;

    onSettings: (settings: ViewportSettings) => void;

    onView: (view: CameraView) => void;

    onFocus: () => void;

    onFrame: () => void;
}


export default function ViewportToolbar({

    settings,

    onSettings,

    onView,

    onFocus,

    onFrame,

}: Props) {

    const [showSettings, setShowSettings] = useState(false);


    function update<K extends keyof ViewportSettings>(

        key: K,

        value: ViewportSettings[K],

    ) {

        onSettings({

            ...settings,

            [key]: value,
        });
    }


    return (

        <div className="viewport-tools">

            <div className="viewport-tool-row">

                <select

                    defaultValue="perspective"

                    title="Camera view"

                    onChange={event => onView(

                        event.target.value as CameraView,
                    )}
                >

                    <option value="perspective">Perspective</option>

                    <option value="top">Top</option>

                    <option value="front">Front</option>

                    <option value="side">Side</option>

                </select>

                <select

                    title="Camera projection"

                    value={settings.projection}

                    onChange={event => update(

                        "projection",

                        event.target.value as ProjectionMode,
                    )}
                >

                    <option value="perspective">Persp.</option>

                    <option value="orthographic">Ortho.</option>

                </select>

                <button

                    title="Frame workspace (Home)"

                    onClick={onFrame}
                >

                    <Maximize size={15} />

                </button>

                <button

                    title="Focus selected entity (F)"

                    onClick={onFocus}
                >

                    <Focus size={15} />

                </button>

                <button

                    title="Toggle grid"

                    className={settings.showGrid ? "active" : ""}

                    onClick={() => update(

                        "showGrid",

                        !settings.showGrid,
                    )}
                >

                    <Grid3X3 size={15} />

                </button>

                <button

                    title="Toggle world axes"

                    className={settings.showAxes ? "active" : ""}

                    onClick={() => update(

                        "showAxes",

                        !settings.showAxes,
                    )}
                >

                    <Axis3D size={15} />

                </button>

                <select

                    value={settings.visualisation}

                    onChange={event => update(

                        "visualisation",

                        event.target.value as VisualisationMode,
                    )}
                >

                    <option value="solid">Solid</option>

                    <option value="wireframe">Wireframe</option>

                    <option value="collision">Collision</option>

                    <option value="combined">Combined</option>

                </select>

                <button

                    title="Rendering settings"

                    className={showSettings ? "active" : ""}

                    onClick={() => setShowSettings(value => !value)}
                >

                    <Settings2 size={15} />

                </button>

            </div>

            {showSettings && (

                <div className="viewport-settings-panel">

                    <div className="section-label">

                        RENDERING SETTINGS

                    </div>

                    <label>

                        FPS limit

                        <select

                            value={settings.fpsLimit}

                            onChange={event => update(

                                "fpsLimit",

                                Number(event.target.value) as FPSLimit,
                            )}
                        >

                            <option value={30}>30 FPS</option>

                            <option value={60}>60 FPS</option>

                            <option value={120}>120 FPS</option>

                            <option value={0}>Unlimited</option>

                        </select>

                    </label>

                    <label>

                        Shadows

                        <input

                            type="checkbox"

                            checked={settings.shadows}

                            onChange={event => update(

                                "shadows",

                                event.target.checked,
                            )}
                        />

                    </label>

                    <label>

                        Render on demand

                        <input

                            type="checkbox"

                            checked={settings.renderOnDemand}

                            onChange={event => update(

                                "renderOnDemand",

                                event.target.checked,
                            )}
                        />

                    </label>

                    <label>

                        Grid spacing

                        <select

                            value={settings.gridSpacing}

                            onChange={event => update(

                                "gridSpacing",

                                Number(event.target.value),
                            )}
                        >

                            <option value={0.1}>0.1 m</option>

                            <option value={0.25}>0.25 m</option>

                            <option value={0.5}>0.5 m</option>

                            <option value={1}>1 m</option>

                            <option value={2}>2 m</option>

                        </select>

                    </label>

                    <label>

                        Background

                        <input

                            type="color"

                            value={settings.background}

                            onChange={event => update(

                                "background",

                                event.target.value,
                            )}
                        />

                    </label>

                    <label>

                        Ground colour

                        <input

                            type="color"

                            value={settings.groundColour}

                            onChange={event => update(

                                "groundColour",

                                event.target.value,
                            )}
                        />

                    </label>

                </div>
            )}

        </div>
    );
}
