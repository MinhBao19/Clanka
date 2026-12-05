"use strict";

const byId = (id) => document.getElementById(id);
const coordinates = ["x", "y", "z", "roll", "pitch", "yaw"];
const dimensions = ["size-x", "size-y", "size-z"];
const degrees = 180 / Math.PI;
const pollIntervalMs = 450;
const idlePollIntervalMs = 2000;

let state = null;
let selectedId = null;
let adding = false;
let busy = false;
let backendChanging = false;
let requestInFlight = false;
let stateRequest = null;
let pollRequest = null;
let pollTimer = null;
let displayedPose = null;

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

function displayScene() {
  return state.camera_scene ?? state.scene;
}

function selectedObject() {
  return displayScene().objects.find((object) => object.object_id === selectedId);
}

function showMessage(message, kind = "") {
  const status = byId("message");
  if (status.textContent !== message) status.textContent = message;
  status.dataset.kind = kind;
}

function editingLocked() {
  return busy || backendChanging || !backendRunning() || state.running === true;
}

function backendRunning() {
  return state?.backend_running === true;
}

function updateControls() {
  const locked = editingLocked();
  byId("run-fields").disabled = locked || !state.simulation_running || !state.models.some((model) => model.available);
  const camera = state?.scene_source === "camera";
  byId("scene-source").disabled = locked;
  byId("scene-source").value = camera ? "camera" : "simulated";
  byId("pose-fields").disabled = locked || camera;
  byId("shuffle").disabled = locked || camera || !state?.tabletop || !state.scene.objects.length;
  byId("add").disabled = locked || camera;
  byId("new-recording").disabled = locked;
  const toggle = byId("backend-toggle");
  const toggleLabel = backendRunning() ? "Stop backend" : "Start backend";
  toggle.disabled = backendChanging || !state;
  toggle.hidden = state?.backend_restartable === false;
  if (toggle.textContent !== toggleLabel) toggle.textContent = toggleLabel;
  byId("refresh").disabled = busy || backendChanging;
  byId("objects").disabled = busy || backendChanging || !state || !displayScene().objects.length;
  const hardware = state?.hardware;
  const udpDemo = hardware?.mode === "demo_arm_udp";
  const preview = hardware?.preview;
  const activeRecording = !byId("recording-select").value;
  byId("hardware-preview").disabled = locked || !state?.preview_id || !activeRecording;
  byId("hardware-controls").hidden = !hardware;
  byId("hardware-align").disabled = locked;
  const executeButton = byId("hardware-execute");
  executeButton.hidden = !hardware;
  byId("simulate").classList.toggle("primary", !hardware);
  executeButton.disabled = locked || !activeRecording;
  byId("hardware-stop").hidden = !hardware?.running;
  const mode = udpDemo ? `Physical Baxter over UDP · default ${hardware.arm} arm` : `Physical Baxter · ${hardware?.arm} arm`;
  byId("hardware-plan").textContent = preview
    ? `${preview.arms.join(" + ")} arm · ${preview.command} · ${preview.actions.map((action) => action.replaceAll("_", " ")).join(" → ")}`
    : hardware ? mode : "";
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
  byId("viewer-label").textContent = !backendRunning() ? "Backend stopped" : live ? "Rerun streaming" : "Recordings only";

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
  const options = displayScene().objects.map((object) => {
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
  const sceneChanged = busy || !state || next.camera_scene || next.revision !== state.revision
    || next.backend_pid !== state.backend_pid || next.running !== state.running || preferredId !== selectedId;
  state = next;
  drawViewer();
  if (sceneChanged) {
    selectedId = displayScene().objects.find((object) => object.object_id === preferredId)?.object_id
      ?? displayScene().objects[0]?.object_id ?? null;
    adding = false;
    byId("frame").textContent = state.camera_status ?? (displayScene().frame_id ? `Frame ${displayScene().frame_id}` : "");
    drawModels();
    drawObjects();
    drawEditor();
  }
  updateControls();
}

async function fetchState(path, message, body, preferredId) {
  if (backendChanging) return;
  if (requestInFlight) {
    if (!pollRequest || message === undefined) return;
    pollRequest.abort();
  }
  clearTimeout(pollTimer);
  requestInFlight = true;
  busy = message !== undefined;
  stateRequest = new AbortController();
  pollRequest = busy ? null : stateRequest;
  const {signal} = stateRequest;
  const caller = busy ? document.activeElement : null;
  updateControls();
  if (busy) showMessage(message);

  let delay = state?.running ? pollIntervalMs : idlePollIntervalMs;
  try {
    const response = await fetch(path, body === undefined ? { signal } : {
      method: "POST",
      signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = await response.json();
    if (signal?.aborted) return;
    if (!response.ok) {
      // Keep the entered pose available for correction after a layout rejection.
      const sameScene = payload.state?.backend_pid === state?.backend_pid
        && payload.state?.revision === state?.revision;
      if (payload.state && !(path === "/api/scene" && response.status === 400 && sameScene)) {
        applyState(payload.state);
      }
      throw new Error(payload.error || `Request failed (HTTP ${response.status}).`);
    }
    if (path === "/api/recordings") byId("recording-select").value = "";
    applyState(payload, preferredId);
    delay = state.running ? pollIntervalMs : idlePollIntervalMs;
    const event = payload.last_event;
    if (!backendRunning()) {
      showMessage(event?.message || "Backend stopped.", "stopped");
    } else if (payload.running) {
      showMessage(event?.message || "Simulation running…", "running");
    } else {
      showMessage(event?.message || "Scene ready.", event?.status === "success" ? "success" : "error");
    }
  } catch (error) {
    if (!signal?.aborted) {
      delay = 1200;
      showMessage(!busy && state?.running ? "Could not refresh simulation status. Retrying…" : error.message, "error");
    }
  } finally {
    if (!signal?.aborted) {
      requestInFlight = false;
      busy = false;
      stateRequest = null;
      pollRequest = null;
      updateControls();
      pollTimer = setTimeout(() => fetchState("/api/state"), delay);
      if (caller && document.activeElement === document.body && caller !== document.body) {
        const objectSelect = byId("objects");
        const focus = caller.id === "delete" ? (objectSelect.disabled ? byId("add") : objectSelect) : caller;
        if (focus?.isConnected && !focus.matches(":disabled")) focus.focus();
      }
    }
  }
}

byId("refresh").addEventListener("click", () => fetchState("/api/state", "Refreshing the scene…"));
byId("recording-select").addEventListener("change", () => {
  drawRecordingLinks();
  updateControls();
});

byId("scene-source").addEventListener("change", (event) => {
  fetchState("/api/scene/source", "Switching object source…", {
    revision: state.revision, source: event.target.value,
  });
});

byId("backend-toggle").addEventListener("click", async () => {
  if (backendChanging || !state) return;
  const running = !backendRunning();
  backendChanging = true;
  clearTimeout(pollTimer);
  stateRequest?.abort();
  stateRequest = pollRequest = null;
  requestInFlight = busy = false;
  updateControls();
  showMessage(running ? "Starting the backend…" : "Stopping the backend…");
  try {
    const response = await fetch("/api/backend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ revision: state.revision, running }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || `Request failed (HTTP ${response.status}).`);
    if (!payload.backend_running) {
      byId("run-form").reset();
      byId("recording-select").value = "";
    }
    applyState(payload);
    showMessage(payload.last_event.message, payload.backend_running ? "success" : "stopped");
  } catch (error) {
    showMessage(error.message, "error");
  } finally {
    backendChanging = false;
    updateControls();
    pollTimer = setTimeout(() => fetchState("/api/state"), state?.running ? pollIntervalMs : idlePollIntervalMs);
  }
});

byId("new-recording").addEventListener("click", () => {
  if (editingLocked()) return;
  fetchState("/api/recordings", "Starting a new recording…", { revision: state.revision });
});

byId("run-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (editingLocked() || !state.simulation_running) return;
  const command = byId("command").value.trim();
  if (!command) {
    showMessage("Enter a command to run.", "error");
    byId("command").focus();
    return;
  }
  byId("recording-select").value = "";
  fetchState("/api/run", "Planning and compiling the motion…", {
    revision: state.revision, command, mode: byId("model").value,
  });
});

byId("hardware-preview").addEventListener("click", () => {
  if (editingLocked() || !state.preview_id) return;
  fetchState("/api/hardware/preview", "Replaying saved run in Rerun…", {
    revision: state.revision, preview_id: state.preview_id,
  });
});

byId("hardware-align").addEventListener("click", () => {
  if (editingLocked()) return;
  fetchState("/api/hardware/align", "Reading Baxter joint positions…", {revision: state.revision});
});

byId("hardware-execute").addEventListener("click", () => {
  const preview = state?.hardware?.preview;
  if (editingLocked() || !state?.hardware || byId("recording-select").value) return;
  const command = byId("command").value.trim();
  if (!command) {
    showMessage("Enter a command to execute on Baxter.", "error");
    byId("command").focus();
    return;
  }
  const mode = byId("model").value;
  const reusePreview = preview && preview.command === command && preview.mode === mode;
  fetchState("/api/hardware/execute", "Preparing simulation and Baxter playback…", {
    revision: state.revision, command, mode, confirmed: true,
    preview_id: reusePreview ? preview.id : null,
  });
});

byId("hardware-stop").addEventListener("click", () => {
  if (!state?.hardware?.running) return;
  fetchState("/api/hardware/stop", "Stopping Baxter command…", { revision: state.revision });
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
