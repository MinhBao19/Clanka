"use strict";

const byId = (id) => document.getElementById(id);
const coordinates = ["x", "y", "z", "roll", "pitch", "yaw"];
const dimensions = ["size-x", "size-y", "size-z"];
const degrees = 180 / Math.PI;
const pollIntervalMs = 450;

let state = null;
let selectedId = null;
let adding = false;
let busy = false;
let requestInFlight = false;
let pollRequest = null;
let pollTimer = null;
let displayedPose = null;
let lastCommandWarning = null;

function showCommandWarning(message) {
  byId("command-warning-message").textContent = message;
  const dialog = byId("command-warning");
  if (!dialog.open) dialog.showModal();
}

byId("dismiss-command-warning").addEventListener("click", () => byId("command-warning").close());

function poseFromTransform(matrix) {
  const cosPitch = Math.hypot(matrix[0][0], matrix[1][0]);
  const pitch = Math.atan2(-matrix[2][0], cosPitch);
  const roll = cosPitch > 1e-12 ? Math.atan2(matrix[2][1], matrix[2][2]) : 0;
  const yaw = cosPitch > 1e-12
    ? Math.atan2(matrix[1][0], matrix[0][0])
    : Math.atan2(-matrix[0][1], matrix[1][1]);
  return [matrix[0][3], matrix[1][3], matrix[2][3], roll * degrees, pitch * degrees, yaw * degrees];
}

function transformFromPose([x, y, z, roll, pitch, yaw]) {
  // Fixed-axis roll, pitch, and yaw in degrees, in the scene frame.
  const [sr, sp, sy] = [roll, pitch, yaw].map((angle) => Math.sin(angle / degrees));
  const [cr, cp, cy] = [roll, pitch, yaw].map((angle) => Math.cos(angle / degrees));
  return [
    [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, x],
    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, y],
    [-sp, cp * sr, cp * cr, z],
    [0, 0, 0, 1],
  ];
}

function selectedObject() {
  return state?.scene.objects.find((object) => object.object_id === selectedId);
}

function showMessage(message, kind = "") {
  const status = byId("message");
  if (status.textContent !== message) status.textContent = message;
  status.dataset.kind = kind;
}

function editingLocked() {
  return busy || !state || state.running === true;
}

function simulationRunning() {
  return state?.simulation_running !== false;
}

function updateControls() {
  const locked = editingLocked();
  byId("run-fields").disabled = locked || !simulationRunning() || !state.models.some((model) => model.available);
  byId("pose-fields").disabled = locked;
  byId("shuffle").disabled = locked || !state?.tabletop || !state.scene.objects.length;
  byId("add").disabled = locked;
  byId("new-recording").disabled = locked;
  const toggle = byId("simulation-toggle");
  const toggleLabel = simulationRunning() ? "Stop simulator" : "Start simulator";
  toggle.disabled = busy || !state;
  if (toggle.textContent !== toggleLabel) toggle.textContent = toggleLabel;
  byId("refresh").disabled = busy;
  byId("objects").disabled = busy || !state?.scene.objects.length;
}

function drawModels() {
  const select = byId("model");
  const previous = select.value;
  select.replaceChildren(...state.models.map((model) => {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = model.available ? model.label : `${model.label} (unavailable)`;
    option.disabled = !model.available;
    return option;
  }));
  select.value = state.models.find((model) => model.id === previous && model.available)?.id
    ?? state.models.find((model) => model.id === "offline" && model.available)?.id
    ?? state.models.find((model) => model.available)?.id ?? "";
}

function drawViewer() {
  const {live, recording_id, recordings = []} = state.rerun;
  byId("viewer-dot").dataset.live = String(live);
  byId("viewer-label").textContent = live ? "Rerun streaming" : "Recordings only";

  const select = byId("recording-select");
  const activeLabel = Number.isInteger(recording_id) ? `Active #${recording_id}` : "Active recording";
  const older = recordings.filter((entry) => entry.id !== recording_id).sort((a, b) => b.id - a.id);
  const options = [new Option(activeLabel, ""), ...older.map(({id}) => new Option(`Recording #${id}`, String(id)))];
  if (options.length !== select.options.length || options.some((option, i) =>
      option.value !== select.options[i].value || option.text !== select.options[i].text)) {
    const previous = select.value;
    select.replaceChildren(...options);
    select.value = options.some((option) => option.value === previous) ? previous : "";
  }
  select.disabled = older.length === 0;
  drawRecordingLinks();
}

function drawRecordingLinks() {
  const selected = byId("recording-select").value;
  const entry = state.rerun.recordings?.find(({id}) => String(id) === selected) ?? state.rerun;
  for (const kind of ["recording", "blueprint"]) {
    const link = byId(kind);
    const url = entry[kind];
    link.hidden = typeof url !== "string" || !url.startsWith("/") || url.startsWith("//");
    if (link.hidden) link.removeAttribute("href");
    else link.href = url;
  }
}

function drawObjects() {
  const select = byId("objects");
  const options = state.scene.objects.map((object) => {
    const label = object.display_label || object.tag;
    const text = label === object.object_id ? label : `${label} · ${object.object_id}`;
    return new Option(text, object.object_id);
  });
  if (adding || options.length === 0) {
    const placeholder = new Option(adding ? "New object" : "No objects in the scene", "");
    placeholder.disabled = true;
    options.unshift(placeholder);
  }
  select.replaceChildren(...options);
  select.value = adding ? "" : selectedId ?? "";
}

function drawEditor() {
  const object = selectedObject();
  const showing = adding || Boolean(object);
  byId("object-form").hidden = !showing;
  if (!showing) return;

  byId("identity").hidden = !adding;
  byId("size-fields").hidden = !adding;
  byId("size-fields").open = false;
  byId("object-id").required = adding;
  byId("tag").required = adding;
  byId("object-id").value = "";
  byId("tag").value = "";
  byId("cancel").hidden = !adding;
  byId("delete").hidden = adding;
  byId("save").textContent = adding ? "Add to scene" : "Apply pose";

  displayedPose = adding ? [0.45, 0, state.tabletop ? "" : 0.05, 0, 0, 0] : poseFromTransform(object.transform);
  coordinates.forEach((key, index) => { byId(key).value = String(displayedPose[index]); });
  byId("z").required = !state.tabletop;
  dimensions.forEach((key) => { byId(key).value = ""; });
}

function applyState(next, preferredId = selectedId) {
  const sceneChanged = busy || !state || next.revision !== state.revision
    || next.running !== state.running || preferredId !== selectedId;
  state = next;
  const event = state.last_event;
  if (event?.kind === "run" && !["success", "running"].includes(event.status)) {
    const key = `${state.revision}:${event.run_id || ""}:${event.status}:${event.message}`;
    if (key !== lastCommandWarning) {
      lastCommandWarning = key;
      showCommandWarning(event.warning?.message || event.message);
    }
  }
  drawViewer();
  if (sceneChanged) {
    selectedId = state.scene.objects.find((object) => object.object_id === preferredId)?.object_id
      ?? state.scene.objects[0]?.object_id ?? null;
    adding = false;
    byId("frame").textContent = `Frame ${state.scene.frame_id}`;
    drawModels();
    drawObjects();
    drawEditor();
  }
  updateControls();
}

async function fetchState(path, message, body, preferredId) {
  if (requestInFlight) {
    if (!pollRequest || message === undefined) return;
    pollRequest.abort();
  }
  clearTimeout(pollTimer);
  requestInFlight = true;
  busy = message !== undefined;
  pollRequest = busy ? null : new AbortController();
  const signal = pollRequest?.signal;
  const caller = busy ? document.activeElement : null;
  updateControls();
  if (busy) showMessage(message);

  let delay = pollIntervalMs;
  try {
    const response = await fetch(path, body === undefined ? { signal } : {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = await response.json();
    if (signal?.aborted) return;
    if (!response.ok) {
      if (payload.state) applyState(payload.state);
      throw new Error(payload.error || `Request failed (HTTP ${response.status}).`);
    }
    if (path === "/api/recordings") byId("recording-select").value = "";
    applyState(payload, preferredId);
    const event = payload.last_event;
    if (!simulationRunning() && path !== "/api/scene") {
      showMessage(payload.running ? "Simulator stopped. Command paused." : "Simulator stopped.", "stopped");
    } else if (payload.running) {
      showMessage(event?.message || "Simulation running…", "running");
    } else {
      showMessage(event?.message || "Scene ready.", event?.status === "success" ? "success" : "error");
    }
  } catch (error) {
    if (!signal?.aborted) {
      delay = 1200;
      showMessage(!busy && state?.running ? "Could not refresh simulation status. Retrying…" : error.message, "error");
      if (path === "/api/run") showCommandWarning(error.message);
    }
  } finally {
    if (!signal?.aborted) {
      requestInFlight = false;
      busy = false;
      pollRequest = null;
      updateControls();
      if (state?.running && simulationRunning()) pollTimer = setTimeout(() => fetchState("/api/state"), delay);
      if (caller && document.activeElement === document.body && caller !== document.body) {
        const objectSelect = byId("objects");
        const focus = caller.id === "delete" ? (objectSelect.disabled ? byId("add") : objectSelect) : caller;
        if (focus?.isConnected && !focus.matches(":disabled")) focus.focus();
      }
    }
  }
}

byId("refresh").addEventListener("click", () => fetchState("/api/state", "Refreshing the scene…"));
byId("recording-select").addEventListener("change", drawRecordingLinks);

byId("simulation-toggle").addEventListener("click", () => {
  if (busy || !state) return;
  const running = !simulationRunning();
  fetchState("/api/simulation", running ? "Starting the simulator…" : "Stopping the simulator…", {
    revision: state.revision, running,
  });
});

byId("new-recording").addEventListener("click", () => {
  if (editingLocked()) return;
  fetchState("/api/recordings", "Starting a new recording…", { revision: state.revision });
});

byId("run-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (editingLocked() || !simulationRunning()) return;
  const command = byId("command").value.trim();
  if (!command) {
    showMessage("Enter a command to run.", "error");
    byId("command").focus();
    return;
  }
  fetchState("/api/run", "Planning and compiling the motion…", {
    revision: state.revision, command, mode: byId("model").value,
  });
});

byId("objects").addEventListener("change", (event) => {
  if (busy || !event.target.value) return;
  selectedId = event.target.value;
  adding = false;
  drawObjects();
  drawEditor();
});

byId("shuffle").addEventListener("click", () => {
  if (editingLocked() || !state.tabletop || !state.scene.objects.length) return;
  fetchState("/api/scene", "Shuffling objects…", { revision: state.revision, operation: "shuffle" });
});

byId("add").addEventListener("click", () => {
  if (editingLocked()) return;
  adding = true;
  drawObjects();
  drawEditor();
  byId("object-id").focus();
});

byId("cancel").addEventListener("click", () => {
  adding = false;
  drawObjects();
  drawEditor();
  byId("add").focus();
});

byId("object-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (editingLocked()) return;
  const placeOnTable = Boolean(state.tabletop) && byId("z").value === "" && !byId("z").validity.badInput;
  const values = coordinates.map((key) => key === "z" && placeOnTable ? 0 : byId(key).valueAsNumber);
  if (!values.every(Number.isFinite)) {
    showMessage("Enter all six pose values.", "error");
    return;
  }
  const object = selectedObject();
  let transform;
  if (!adding && values.slice(3).every((value, index) => value === displayedPose[index + 3])) {
    transform = object.transform.map((row, index) => index < 3 ? [...row.slice(0, 3), values[index]] : [...row]);
  } else {
    transform = transformFromPose(values);
  }

  if (!adding) {
    fetchState("/api/scene", "Applying the pose…", {
      revision: state.revision, operation: "move", object_id: selectedId, transform, place_on_table: placeOnTable,
    });
    return;
  }

  const object_id = byId("object-id").value.trim();
  const tag = byId("tag").value.trim();
  if (!object_id || !tag) {
    showMessage("Enter an object ID and a type tag.", "error");
    byId(!object_id ? "object-id" : "tag").focus();
    return;
  }
  const draft = { object_id, tag, transform };
  if (dimensions.some((key) => byId(key).value !== "")) {
    const size = dimensions.map((key) => byId(key).valueAsNumber);
    if (!size.every((value) => Number.isFinite(value) && value > 0)) {
      showMessage("Enter three positive dimensions to set the object size.", "error");
      return;
    }
    draft.size_m = size;
  }
  fetchState("/api/scene", "Adding the object…", {
    revision: state.revision, operation: "add", object: draft, place_on_table: placeOnTable,
  }, object_id);
});

byId("delete").addEventListener("click", () => {
  if (editingLocked()) return;
  fetchState("/api/scene", "Deleting the object…", {
    revision: state.revision, operation: "delete", object_id: selectedId,
  });
});

fetchState("/api/state", "Loading the controller…");
