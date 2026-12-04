import {
    useEffect,
    useRef,
    useState,
} from "react";

import {
    Lock,
    Unlock,
    RotateCcw,
} from "lucide-react";

import type {
    JointInfo,
    JointState,
} from "../types/robotsim";

import {
    formatJointValue,
    fromDisplayValue,
    getJointLimitFraction,
    getJointRange,
    getJointUnit,
    isNearJointLimit,
    isValidJointTarget,
    toDisplayValue,
} from "../control/jointUnits";

import type {
    AngularUnit,
    CommandMode,
} from "../control/jointUnits";

interface JointControlProps {
    joint: JointInfo;

    state: JointState | undefined;

    commanded: number | undefined;

    angularUnit: AngularUnit;

    commandMode: CommandMode;

    locked: boolean;

    disabled: boolean;

    onLock: () => void;

    onCommand: (
        value: number,
        immediate: boolean,
    ) => void;
}

export default function JointControl({
    joint,
    state,
    commanded,
    angularUnit,
    commandMode,
    locked,
    disabled,
    onLock,
    onCommand,
}: JointControlProps) {

    const measured =
        typeof state?.position === "number"
            ? state.position
            : undefined;

    const velocity =
        typeof state?.velocity === "number"
            ? state.velocity
            : undefined;

    const reference =
        commanded
        ?? measured
        ?? joint.default_position[0]
        ?? 0;

    const [draft, setDraft] = useState(reference);

    const [input, setInput] = useState(
        formatJointValue(
            reference,
            joint,
            angularUnit,
        ),
    );

    const [editing, setEditing] = useState(false);

    const [inputError, setInputError] = useState("");

    const [rangeReference, setRangeReference] =
        useState(reference);

    const dragging = useRef(false);

    const changed = useRef(false);

    const draftRef = useRef(reference);

    const [minimum, maximum] = getJointRange(
        joint,
        rangeReference,
    );

    const unit = getJointUnit(joint, angularUnit);

    const inactive = locked || disabled;

    const nearLimit =
        measured !== undefined
        && isNearJointLimit(joint, measured);

    const measuredFraction =
        measured === undefined
            ? null
            : getJointLimitFraction(joint, measured);

    const commandedFraction =
        commanded === undefined
            ? null
            : getJointLimitFraction(joint, commanded);

    useEffect(() => {
        if (editing || dragging.current) return;

        draftRef.current = reference;

        setDraft(reference);

        setInput(
            formatJointValue(
                reference,
                joint,
                angularUnit,
            ),
        );

    }, [
        reference,
        editing,
        joint,
        angularUnit,
    ]);

    useEffect(() => {
        if (!joint.limited) {
            if (
                reference < minimum
                || reference > maximum
            ) {
                setRangeReference(reference);
            }
        }

    }, [
        reference,
        minimum,
        maximum,
        joint.limited,
    ]);

    useEffect(() => {
        setInput(
            formatJointValue(
                draftRef.current,
                joint,
                angularUnit,
            ),
        );

        setInputError("");

    }, [angularUnit, joint]);

    function updateDraft(value: number) {
        draftRef.current = value;

        setDraft(value);

        setInput(
            formatJointValue(
                value,
                joint,
                angularUnit,
            ),
        );

        setInputError("");
    }

    function submit(
        value: number,
        immediate: boolean,
    ): boolean {
        if (inactive) return false;

        if (!isValidJointTarget(joint, value)) {
            setInputError("Target outside valid joint range");
            return false;
        }

        setInputError("");

        onCommand(value, immediate);

        return true;
    }

    function finishSlider() {
        if (changed.current) {
            submit(draftRef.current, true);
        }

        dragging.current = false;
        changed.current = false;

        setEditing(false);
    }

    function commitInput() {
        if (inactive) return;

        if (input.trim() === "") {
            setInputError("Enter a numeric target");
            return;
        }

        const displayed = Number(input);

        const value = fromDisplayValue(
            displayed,
            joint,
            angularUnit,
        );

        if (submit(value, true)) {
            updateDraft(value);
            setEditing(false);
        }
    }

    function restoreDefault() {
        const value = joint.default_position[0];

        if (value === undefined) return;

        if (submit(value, true)) {
            updateDraft(value);
            setEditing(false);
        }
    }

    function cancelEditing() {
        dragging.current = false;
        changed.current = false;

        updateDraft(reference);

        setEditing(false);
    }

    const error =
        commanded !== undefined
        && measured !== undefined
            ? commanded - measured
            : undefined;

    return (
        <div
            className={[
                "advanced-joint-control",
                locked ? "joint-locked" : "",
                nearLimit ? "joint-near-limit" : "",
            ].join(" ")}
        >
            <div className="advanced-joint-heading">
                <div>
                    <strong>{joint.name}</strong>

                    <small>{joint.type}</small>
                </div>

                <button
                    className={locked ? "active" : ""}
                    title={
                        locked
                            ? "Unlock joint controls"
                            : "Lock joint controls"
                    }
                    onClick={() => {
                        cancelEditing();
                        onLock();
                    }}
                    disabled={disabled}
                >
                    {locked
                        ? <Lock size={14} />
                        : <Unlock size={14} />}
                </button>
            </div>

            <div className="joint-readouts">
                <div>
                    <span>Measured</span>

                    <strong className="numeric">
                        {measured === undefined
                            ? "—"
                            : `${formatJointValue(
                                measured,
                                joint,
                                angularUnit,
                            )} ${unit}`}
                    </strong>
                </div>

                <div>
                    <span>Studio target</span>

                    <strong className="numeric joint-target-value">
                        {commanded === undefined
                            ? "—"
                            : `${formatJointValue(
                                commanded,
                                joint,
                                angularUnit,
                            )} ${unit}`}
                    </strong>
                </div>

                <div>
                    <span>Target error</span>

                    <strong className="numeric">
                        {error === undefined
                            ? "—"
                            : `${formatJointValue(
                                error,
                                joint,
                                angularUnit,
                            )} ${unit}`}
                    </strong>
                </div>

                <div>
                    <span>Velocity</span>

                    <strong className="numeric">
                        {velocity === undefined
                            ? "—"
                            : `${formatJointValue(
                                velocity,
                                joint,
                                angularUnit,
                            )} ${unit}/s`}
                    </strong>
                </div>
            </div>

            {joint.limited && (
                <div
                    className="joint-limit-track"
                    title="Measured position and Studio target relative to joint limits"
                >
                    <div className="joint-limit-zone left" />

                    <div className="joint-limit-zone right" />

                    {measuredFraction !== null && (
                        <div
                            className="joint-measured-marker"
                            style={{
                                left: `${measuredFraction * 100}%`,
                            }}
                        />
                    )}

                    {commandedFraction !== null && (
                        <div
                            className="joint-target-marker"
                            style={{
                                left: `${commandedFraction * 100}%`,
                            }}
                        />
                    )}
                </div>
            )}

            <input
                className="advanced-joint-slider"
                type="range"
                min={minimum}
                max={maximum}
                step={
                    joint.type === "prismatic"
                        ? 0.0001
                        : 0.001
                }
                value={
                    Math.max(
                        minimum,
                        Math.min(maximum, draft),
                    )
                }
                disabled={inactive}
                onPointerDown={event => {
                    dragging.current = true;
                    changed.current = false;

                    setEditing(true);

                    event.currentTarget.setPointerCapture(
                        event.pointerId,
                    );
                }}
                onChange={event => {
                    const value = Number(event.target.value);

                    changed.current = true;

                    setEditing(true);

                    updateDraft(value);

                    if (commandMode === "live") {
                        submit(value, false);
                    }
                }}
                onPointerUp={finishSlider}
                onPointerCancel={cancelEditing}
                onKeyUp={finishSlider}
                onBlur={finishSlider}
            />

            <div className="joint-range">
                <span>
                    {formatJointValue(
                        minimum,
                        joint,
                        angularUnit,
                    )}
                </span>

                <span>
                    {joint.limited
                        ? "Joint limits"
                        : "Display range"}
                </span>

                <span>
                    {formatJointValue(
                        maximum,
                        joint,
                        angularUnit,
                    )}
                </span>
            </div>

            <div className="joint-numeric-control">
                <label>Target</label>

                <input
                    type="number"
                    step="any"
                    value={input}
                    disabled={inactive}
                    aria-label={`${joint.name} target in ${unit}`}
                    onFocus={() => setEditing(true)}
                    onChange={event => {
                        setEditing(true);
                        setInput(event.target.value);
                        setInputError("");
                    }}
                    onKeyDown={event => {
                        if (event.key === "Enter") {
                            commitInput();
                        }

                        if (event.key === "Escape") {
                            cancelEditing();
                        }
                    }}
                />

                <span>{unit}</span>

                <button
                    onClick={commitInput}
                    disabled={inactive}
                >
                    Set
                </button>
            </div>

            {inputError && (
                <div className="joint-input-error">
                    {inputError}
                </div>
            )}

            {nearLimit && (
                <div className="joint-limit-warning">
                    Approaching joint limit
                </div>
            )}

            <button
                className="joint-default-button"
                onClick={restoreDefault}
                disabled={inactive}
            >
                <RotateCcw size={12} />

                Restore default
            </button>
        </div>
    );
}
