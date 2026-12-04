import {

    Bot,

    Box,

    ChevronDown,

    Layers3,

    Lightbulb,

    Globe,

} from "lucide-react";

import type {

    Entity,

    SceneInfo,

} from "../types/robotsim";


interface SceneExplorerProps {

    scene: SceneInfo | null;

    selected: string | null;

    onSelect: (entity: Entity) => void;
}


function EntityIcon({ type }: { type: string }) {

    switch (type) {

        case "robot":

            return <Bot size={16} />;

        case "object":

            return <Box size={16} />;

        case "light":

            return <Lightbulb size={16} />;

        default:

            return <Globe size={16} />;
    }
}


export default function SceneExplorer({

    scene,

    selected,

    onSelect,

}: SceneExplorerProps) {

    return (

        <aside className="panel scene-panel">

            <div className="panel-heading">

                <Layers3 size={15} />

                SCENE EXPLORER

            </div>

            {scene ? (

                <>

                    <div className="scene-root">

                        <ChevronDown size={14} />

                        {scene.name}

                    </div>

                    <div className="entity-list">

                        {scene.entities.map(entity => (

                            <button

                                key={entity.id}

                                className={

                                    "entity-row " +

                                    (

                                        selected === entity.name

                                            ? "selected"

                                            : ""
                                    )
                                }

                                onClick={() => onSelect(entity)}
                            >

                                <EntityIcon type={entity.type} />

                                <span>{entity.name}</span>

                                <small>{entity.type}</small>

                            </button>
                        ))}

                    </div>

                    <div className="panel-section">

                        <div className="section-label">

                            WORKSPACE

                        </div>

                        <div className="property-row">

                            <span>Entities</span>

                            <strong>{scene.entity_count}</strong>

                        </div>

                        <div className="property-row">

                            <span>Robots</span>

                            <strong>

                                {scene.robot_names.length}

                            </strong>

                        </div>

                    </div>

                </>

            ) : (

                <div className="empty-panel">

                    Waiting for simulation...

                </div>
            )}

        </aside>
    );
}
