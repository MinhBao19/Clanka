import {
    createContext,
    useCallback,
    useContext,
    useMemo,
    useState,
} from "react";

import type {
    ReactNode,
    Dispatch,
    SetStateAction,
} from "react";

import type {
    Pose,
} from "../types/kinematics";

import {
    identityPose,
} from "../utils/cartesianMath";


export type CartesianInteractionMode =
    | "manual"
    | "preview"
    | "live";


export type CartesianGizmoMode =
    | "translate"
    | "rotate";


export type CartesianGizmoSpace =
    | "reference"
    | "tool";


export interface CartesianWorkspaceState {
    robotName: string | null;

    active: boolean;

    body: string;
    bodyId: number | null;
    referenceBodyId: number | null;

    referenceBody: string | null;

    target: Pose;

    tool: Pose;

    targetReady: boolean;

    interactionMode: CartesianInteractionMode;

    gizmoMode: CartesianGizmoMode;

    gizmoSpace: CartesianGizmoSpace;

    showCurrentPose: boolean;

    showTargetPose: boolean;

    showGhost: boolean;
    ghostPoses: Record<number, Pose> | null;

    showGizmo: boolean;

    translationSnap: number | null;

    rotationSnap: number | null;

    dragging: boolean;
}


export interface CartesianWorkspaceContextValue {
    workspace: CartesianWorkspaceState;

    activate: (robotName: string) => void;

    deactivate: (robotName: string) => void;

    update: (
        robotName: string,
        patch: Partial<
            Omit<CartesianWorkspaceState, "robotName">
        >,
    ) => void;

    setTarget: (
        robotName: string,
        action: SetStateAction<Pose>,
    ) => void;

    reset: () => void;
}


export function createCartesianWorkspace(
    robotName: string | null = null,
): CartesianWorkspaceState {
    return {
        robotName,

        active: false,

        body: "",
        bodyId: null,
        referenceBodyId: null,

        referenceBody: null,

        target: identityPose(),

        tool: identityPose(),

        targetReady: false,

        interactionMode: "manual",

        gizmoMode: "translate",

        gizmoSpace: "reference",

        showCurrentPose: true,

        showTargetPose: true,

        showGhost: true,
        ghostPoses: null,

        showGizmo: true,

        translationSnap: null,

        rotationSnap: null,

        dragging: false,
    };
}


const CartesianWorkspaceContext =
    createContext<CartesianWorkspaceContextValue | null>(
        null,
    );


interface ProviderProps {
    children: ReactNode;
}


export function CartesianWorkspaceProvider({
    children,
}: ProviderProps) {

    const [workspace, setWorkspace] =
        useState<CartesianWorkspaceState>(
            () => createCartesianWorkspace(),
        );

    const activate = useCallback(
        (robotName: string) => {
            setWorkspace(previous => {
                if (previous.robotName === robotName) {
                    if (previous.active) {
                        return previous;
                    }

                    return {
                        ...previous,
                        active: true,
                    };
                }

                return {
                    ...createCartesianWorkspace(robotName),
                    active: true,
                };
            });
        },
        [],
    );

    const deactivate = useCallback(
        (robotName: string) => {
            setWorkspace(previous => {
                if (
                    previous.robotName !== robotName
                    || !previous.active
                ) {
                    return previous;
                }

                return {
                    ...previous,
                    active: false,
                    interactionMode: "manual",
                    ghostPoses: null,
                    dragging: false,
                };
            });
        },
        [],
    );

    const update = useCallback(
        (
            robotName: string,
            patch: Partial<
                Omit<CartesianWorkspaceState, "robotName">
            >,
        ) => {
            setWorkspace(previous => {
                if (previous.robotName !== robotName) {
                    return previous;
                }

                const changed = Object.entries(patch).some(
                    ([key, value]) =>
                        !Object.is(
                            previous[
                                key as keyof CartesianWorkspaceState
                            ],
                            value,
                        ),
                );

                if (!changed) {
                    return previous;
                }

                return {
                    ...previous,
                    ...patch,
                };
            });
        },
        [],
    );

    const setTarget = useCallback(
        (
            robotName: string,
            action: SetStateAction<Pose>,
        ) => {
            setWorkspace(previous => {
                if (previous.robotName !== robotName) {
                    return previous;
                }

                const target =
                    typeof action === "function"
                        ? action(previous.target)
                        : action;

                if (Object.is(previous.target, target)) {
                    return previous;
                }

                return {
                    ...previous,
                    target,
                };
            });
        },
        [],
    );

    const reset = useCallback(() => {
        setWorkspace(createCartesianWorkspace());
    }, []);

    const value = useMemo<CartesianWorkspaceContextValue>(
        () => ({
            workspace,
            activate,
            deactivate,
            update,
            setTarget,
            reset,
        }),
        [
            workspace,
            activate,
            deactivate,
            update,
            setTarget,
            reset,
        ],
    );

    return (
        <CartesianWorkspaceContext.Provider value={value}>
            {children}
        </CartesianWorkspaceContext.Provider>
    );
}


export function useCartesianWorkspace():
    CartesianWorkspaceContextValue {

    const context = useContext(
        CartesianWorkspaceContext,
    );

    if (!context) {
        throw new Error(
            "useCartesianWorkspace must be used inside "
            + "CartesianWorkspaceProvider.",
        );
    }

    return context;
}


export function useCartesianTarget(
    robotName: string,
): [
    Pose,
    Dispatch<SetStateAction<Pose>>,
] {

    const {
        workspace,
        setTarget,
    } = useCartesianWorkspace();

    const fallback = useMemo(
        () => identityPose(),
        [],
    );

    const target =
        workspace.robotName === robotName
            ? workspace.target
            : fallback;

    const updateTarget = useCallback(
        (action: SetStateAction<Pose>) => {
            setTarget(robotName, action);
        },
        [robotName, setTarget],
    );

    return [
        target,
        updateTarget,
    ];
}
