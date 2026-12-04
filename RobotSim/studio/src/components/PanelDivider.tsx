import type { PointerEvent as ReactPointerEvent } from "react";

import { GripVertical } from "lucide-react";


interface Props {

    side: "left" | "right";

    width: number;

    onResize: (width: number) => void;

    onToggle: () => void;
}


export default function PanelDivider({

    side,

    width,

    onResize,

    onToggle,

}: Props) {

    function startResize(

        event: ReactPointerEvent<HTMLDivElement>,

    ) {

        if (event.button !== 0) return;

        event.preventDefault();

        const element = event.currentTarget;

        const startX = event.clientX;

        const startWidth = width;

        element.setPointerCapture(event.pointerId);

        const move = (moveEvent: PointerEvent) => {

            const delta = moveEvent.clientX - startX;

            const nextWidth = startWidth +

                (side === "left" ? delta : -delta);

            onResize(

                Math.max(160, Math.min(550, nextWidth)),
            );
        };

        const finish = () => {

            element.removeEventListener("pointermove", move);

            element.removeEventListener("pointerup", finish);

            element.removeEventListener("pointercancel", finish);

            document.body.style.cursor = "";

            document.body.style.userSelect = "";
        };

        document.body.style.cursor = "col-resize";

        document.body.style.userSelect = "none";

        element.addEventListener("pointermove", move);

        element.addEventListener("pointerup", finish);

        element.addEventListener("pointercancel", finish);
    }


    return (

        <div

            className="panel-divider"

            title="Drag to resize. Double-click to collapse."

            onPointerDown={startResize}

            onDoubleClick={onToggle}
        >

            <GripVertical size={11} />

        </div>
    );
}
