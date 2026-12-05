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

function updateControls() {
  const locked = editingLocked();
  byId("run-fields").disabled = locked || !state.models.some((model) => model.available);
  byId("pose-fields").disabled = locked;
  byId("add").disabled = locked;
  byId("refresh").disabled = busy;
  for (const button of byId("objects").querySelectorAll("button")) button.disabled = busy;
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
  byId("viewer-dot").dataset.live = String(state.rerun.live);
  byId("viewer-label").textContent = state.rerun.live ? "Rerun streaming" : "Recordings only";
  for (const kind of ["recording", "blueprint"]) {
    const link = byId(kind);
    const url = state.rerun[kind];
    link.hidden = typeof url !== "string" || !url.startsWith("/") || url.startsWith("//");
    if (link.hidden) link.removeAttribute("href");
    else link.href = url;
  }
}

function drawObjects() {
  byId("empty-list").hidden = state.scene.objects.length > 0;
  byId("empty-list").textContent = "The scene is empty.";
  byId("objects").replaceChildren(...state.scene.objects.map((object) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    const text = document.createElement("span");
    const title = document.createElement("span");
    const id = document.createElement("span");
    button.type = "button";
    button.className = "object-button";
    button.dataset.id = object.object_id;
    button.setAttribute("aria-pressed", String(!adding && selectedId === object.object_id));
    title.className = "object-title";
    title.textContent = object.display_label || object.tag;
    id.className = "id";
    id.textContent = object.object_id;
    text.append(title, id);
    button.append(text);
    item.append(button);
    return item;
  }));
}

function drawEditor() {
  const object = selectedObject();
  const showing = adding || Boolean(object);
  byId("empty-editor").hidden = showing;
  byId("object-form").hidden = !showing;
  if (!showing) return;

  byId("editor-title").textContent = adding ? "New object" : "Object pose";
  byId("selected-id").textContent = adding ? "" : object.object_id;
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

  displayedPose = adding ? [0.45, 0, 0.05, 0, 0, 0] : poseFromTransform(object.transform);
  coordinates.forEach((key, index) => { byId(key).value = String(displayedPose[index]); });
  dimensions.forEach((key) => { byId(key).value = ""; });
}

function applyState(next, preferredId = selectedId) {
  const sceneChanged = busy || !state || next.revision !== state.revision
    || next.running !== state.running || preferredId !== selectedId;
  state = next;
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
  if (requestInFlight) return;
  clearTimeout(pollTimer);
  requestInFlight = true;
  busy = message !== undefined;
  const caller = busy ? document.activeElement : null;
  updateControls();
  if (busy) showMessage(message);

  let delay = pollIntervalMs;
  try {
    const response = await fetch(path, body === undefined ? {} : {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = await response.json();
    if (!response.ok) {
      if (payload.state) applyState(payload.state);
      throw new Error(payload.error || `Request failed (HTTP ${response.status}).`);
    }
    applyState(payload, preferredId);
    const event = payload.last_event;
    if (payload.running) {
      showMessage(event?.message || "Simulation running…", "running");
    } else {
      showMessage(event?.message || "Scene ready.", event?.status === "success" ? "success" : "error");
    }
  } catch (error) {
    delay = 1200;
    showMessage(!busy && state?.running ? "Could not refresh simulation status. Retrying…" : error.message, "error");
  } finally {
    requestInFlight = false;
    busy = false;
    updateControls();
    if (state?.running) pollTimer = setTimeout(() => fetchState("/api/state"), delay);
    if (caller && document.activeElement === document.body && caller !== document.body) {
      const focus = caller?.id === "delete"
        ? byId("objects").querySelector('[aria-pressed="true"]') || byId("add")
        : caller;
      if (focus?.isConnected && !focus.matches(":disabled")) focus.focus();
    }
  }
}

byId("refresh").addEventListener("click", () => fetchState("/api/state", "Refreshing the scene…"));

byId("run-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (editingLocked()) return;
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

byId("objects").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-id]");
  if (!button || busy) return;
  selectedId = button.dataset.id;
  adding = false;
  drawObjects();
  drawEditor();
  byId("objects").querySelector('[aria-pressed="true"]').focus();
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
  const values = coordinates.map((key) => byId(key).valueAsNumber);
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
      revision: state.revision, operation: "move", object_id: selectedId, transform,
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
    revision: state.revision, operation: "add", object: draft,
  }, object_id);
});

byId("delete").addEventListener("click", () => {
  if (editingLocked()) return;
  fetchState("/api/scene", "Deleting the object…", {
    revision: state.revision, operation: "delete", object_id: selectedId,
  });
});

fetchState("/api/state", "Loading the controller…");
