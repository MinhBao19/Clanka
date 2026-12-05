# Baxter tabletop reasoning

The reasoning stage takes a list of tagged objects with poses and a text
command, then builds a sequence of actions. The demo is a tabletop state
simulation with a fixed scene fixture.

## Try the demo

Run from the repository root with Python 3.10 or later:

```bash
python3 -m reasoning serve
```

Open [the tabletop demo](http://127.0.0.1:8765/). Choose a command preset or
type a command, generate a plan, then play it or advance it one step at a
time. **Offline simulation** uses a small deterministic
decision substitute. **JEV** sends the command, scene and bounded choices to
the configured provider. Set `TYPESAFE_API_KEY` and its provider's
`TYPESAFE_BASE_URL` in the shell or the repository's local `.env` before
launching the server. For a JevModel key, use `TYPESAFE_BASE_URL=https://jevmodel.org`.
The client appends `/v1/systemone`. Unset `TYPESAFE_BASE_URL` to use the default
TypeSafe endpoint. Exported variables take precedence, and
`TYPESAFE_JEV_MODEL` optionally selects the model.

**Live ChatGPT** uses the OpenAI Responses API with one declared choice per
decision. Set `OPENAI_API_KEY` in the shell or the repository's local `.env`
and restart the demo server. The default is `gpt-5.4-mini`. Set `OPENAI_MODEL`
to select another model that supports Structured Outputs. The demo keeps the
API key on the server and sends the command, scene, and choices to OpenAI when
you select this backend. JEV remains the CLI default.

The browser preview can also open `reasoning/demo.html` directly to replay
the bundled examples. Use the local server to plan new commands with any backend.

Get the same structured result from the terminal:

```bash
python3 -m reasoning plan --mode offline --command "Reach toward the glass, then tilt left."
python3 -m reasoning plan --mode offline --command "Move the glass 2 cm left."
python3 -m reasoning plan --mode jev --command "Reach left toward the bottle."
python3 -m reasoning plan --mode openai --command "Press right on the coffee coaster."
```

## Scene and output

See [demo_scene.json](demo_scene.json) for the input shape. Each object has a
unique `object_id`, a `tag`, and a row-major 4×4 `transform` from the object's
local frame to the scene frame. The optional `size_m` contains full XYZ
extents in metres.

All decision backends can select five captured primitives and the composed
`move_relative` action. Each instruction has an `action` ID, an `arm` and
an `object_id`. Captured primitives can use a null object ID for a
free-space motion. Targets can be
named individually, selected as a group, or excluded. Join successive
motions with `then`. Scene tags help resolve names and any object can be a
target. The planner returns a status when the request is ambiguous or
requires a motion outside the catalog.

For example, “Move the glass 2 cm left” produces the following action for
the default scene.

```json
{"action": "move_relative", "arm": "right", "object_id": "glass_1", "offset_m": [0, 0.02, 0]}
```

The offset is a translation in scene coordinates. Forward is +X, left is
+Y and up is +Z. “Slightly” or an omitted distance means 5 cm. Moving an
object preserves its orientation. The browser preview shows its updated XYZ
coordinates after each move.

See the [motion documentation](../motion/README.md) for the capture counts,
import procedure, and simulator behaviour.
