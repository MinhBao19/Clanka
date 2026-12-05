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
python3 -m reasoning plan --mode offline
python3 -m reasoning plan --mode jev --scene reasoning/demo_scene.json \
  --command "Pour the bottle and can into the glass."
python3 -m reasoning plan --mode openai --command "Put everything except the bottle into the bin."
python3 -m reasoning plan --mode offline --command "Put the glass into the bin."
python3 -m reasoning plan --mode offline --command "Move the glass and bottle and trash into the bin."
python3 -m reasoning plan --mode offline --command "Put all other items into the trash bin."
python3 -m reasoning plan --mode offline --command "Put everything except the bottle into the bin."
python3 -m reasoning plan --mode offline --command "Pour the can onto the coffee coaster."
```

## Scene and output

See [demo_scene.json](demo_scene.json) for the input shape. The scene has a
`frame_id` and an `objects` array. Each entry has a unique `object_id`, a type
`tag`, and a row-major 4×4 `transform` mapping object coordinates into that
frame. The tabletop demo uses X and Y across the table and Z up, in metres.
An object can also carry `size_m`, its full X/Y/Z extents in its own frame,
and `size_source`, which records where the dimensions came from. These
fields follow the object into the final scene. The demo fixture uses voxel
mesh bounds.
Tags and display labels help resolve object references in commands. Any
distinct object IDs can be the source and destination of these actions.
The destination provides a reference pose, with optional geometric offsets
measured in its local frame. For example, `placement_offset_m` puts the demo
glass's origin above the coaster surface.

The selected backend resolves the action, source objects, and any destination. Commands can name
sources, select every eligible object, describe a group
such as all cans, or name items to exclude. Named sources execute in the
command's order. Groups execute in scene order. The planner returns a
sequence only after checking the goal and confirming the gripper is empty.

- **Placement.** Pick up each named source, move it to the shared
  destination, and release it on or inside as requested.
- **Relative move.** `Move the glass 10 cm left` picks it up and releases
  it 10 cm from its starting position with the same rotation. The default
  distance is 5 cm. Directions follow the scene axes (+X forward, +Y left,
  +Z up). Horizontal diagonals use the stated total distance.
- **Pouring.** Pick up the source, move it above the destination, tilt it,
  return it upright, and put it back at its original pose. The result
  distinguishes pouring into an object from pouring onto it. A command can
  name several sources in one pour plan.
- **Wave and mix.** `Wave the bottle around` raises and sweeps the held
  object. `Mix the contents of the glass` rotates the wrist back and forth.
  Each gesture returns the object to its original pose.

Movement instructions include object IDs and a 4×4 target transform where
applicable. Any destination can specify `pour_offset_m`, `drop_offset_m`,
or `inside_offset_m` in its local frame. The tabletop
demo treats liquid transfer and disposal as simulated state changes.
Ambiguity, unsupported commands and plans that cannot reach their goal return
a status and a message.

```bash
python3 -m pytest tests/test_reasoning_*.py
```
