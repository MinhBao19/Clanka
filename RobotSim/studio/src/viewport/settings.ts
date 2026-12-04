export type CameraView =
    | "perspective"
    | "top"
    | "front"
    | "side";

export type ProjectionMode =
    | "perspective"
    | "orthographic";

export type VisualisationMode =
    | "solid"
    | "wireframe"
    | "collision"
    | "combined";

export type FPSLimit = 30 | 60 | 120 | 0;


export interface ViewportSettings {

    fpsLimit: FPSLimit;

    shadows: boolean;

    showGrid: boolean;

    showAxes: boolean;

    visualisation: VisualisationMode;

    projection: ProjectionMode;

    background: string;

    groundColour: string;

    gridSpacing: number;

    renderOnDemand: boolean;
}


export const DEFAULT_VIEWPORT_SETTINGS: ViewportSettings = {

    fpsLimit: 60,

    shadows: true,

    showGrid: true,

    showAxes: true,

    visualisation: "solid",

    projection: "perspective",

    background: "#171d26",

    groundColour: "#343d48",

    gridSpacing: 0.5,

    renderOnDemand: true,
};


const STORAGE_KEY = "robotsim.viewport.settings.v1";


export function loadViewportSettings(): ViewportSettings {

    try {

        const raw = localStorage.getItem(STORAGE_KEY);

        if (!raw) {

            return { ...DEFAULT_VIEWPORT_SETTINGS };
        }

        const saved = JSON.parse(raw);

        const settings = {

            ...DEFAULT_VIEWPORT_SETTINGS,

            ...saved,
        };

        if (![0, 30, 60, 120].includes(settings.fpsLimit)) {

            settings.fpsLimit = 60;
        }

        if (!["perspective", "orthographic"].includes(
            settings.projection,
        )) {

            settings.projection = "perspective";
        }

        if (!["solid", "wireframe", "collision", "combined"].includes(
            settings.visualisation,
        )) {

            settings.visualisation = "solid";
        }

        return settings;

    } catch {

        return { ...DEFAULT_VIEWPORT_SETTINGS };
    }
}


export function saveViewportSettings(
    settings: ViewportSettings,
): void {

    try {

        localStorage.setItem(

            STORAGE_KEY,

            JSON.stringify(settings),
        );

    } catch {

        // Browser storage may be unavailable.
    }
}
