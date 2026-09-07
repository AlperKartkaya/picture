const SCENARIOS = {
  "hidden-motion": "data/hidden-motion.json",
  "receiver-already-sees": "data/receiver-already-sees.json",
};
const NS = "http://www.w3.org/2000/svg";

const state = {
  replay: null,
  tick: 0,
  playing: true,
  compare: true,
  method: "conditioned",
  reference: "none",
  selected: "message",
  phase: 0,
  guideStep: -1,
  lastTime: performance.now(),
};

const els = Object.fromEntries([
  "scenario", "method", "reference", "compare", "guide", "world-grid", "status-strip", "timeline", "time",
  "tick-state", "play", "restart", "previous", "next", "inspector", "inspector-title",
  "inspector-content", "advanced-content", "close-inspector", "loading", "error",
  "guide-callout", "guide-count", "guide-title", "guide-copy", "guide-next", "outcome-track",
].map((id) => [id, document.getElementById(id)]));

function guideSteps() {
  if (state.replay.metadata.scenario === "Receiver already sees") {
    return [
      ["world", "The same recorded world", "This is a saved simulator episode, not a fabricated success case."],
      ["sensors", "B gains direct sight", "The receiver sees the target while A's sensor does not."],
      ["belief", "B can update directly", "B's hollow belief marker now follows its own target observation."],
      ["before", "B already predicts", "The amber cross is B's next-position prediction without any message."],
      ["sender", "A is missing the target", "A has no current target observation to contribute at this moment."],
      ["message", "The protocol still sends", "The current method transmits every step; it has no learned send-or-skip gate."],
      ["after", "Communication can hurt", "At this tick the message moves B's prediction farther away. Both lanes use the identical world."],
    ];
  }
  return [
    ["world", "The recorded world", "The solid target and both agents come from one saved simulator episode."],
    ["sensors", "Different views", "The dashed circles are sensors. A sees the target; B does not."],
    ["belief", "What B remembers", "The hollow marker is B's last-known target position, not ground truth."],
    ["before", "What B predicts alone", "The amber cross is B's next-position prediction without a message."],
    ["sender", "What A knows", "A has a current target observation that B lacks."],
    ["message", "A sends", "The moving packet carries the selected representation. Click it to inspect the actual payload."],
    ["after", "Did it help?", "The green ring is B's prediction after fusion. Both sides replay the identical world."],
  ];
}

function svg(tag, attributes = {}, text = null) {
  const node = document.createElementNS(NS, tag);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
  if (text !== null) node.textContent = text;
  return node;
}

function number(value, digits = 3) {
  return Number(value).toFixed(digits);
}

function vector(values) {
  return `[${values.map((value) => number(value)).join(", ")}]`;
}

function methodDefinition(id = state.method) {
  return state.replay.methods.find((method) => method.id === id);
}

function currentFrame() {
  return state.replay.frames[state.tick];
}

function methodFrame(id = state.method) {
  return currentFrame().methods[id];
}

function point(position, width, height) {
  const limit = state.replay.world.limit;
  const pad = 36;
  return {
    x: pad + ((position[0] + limit) / (2 * limit)) * (width - 2 * pad),
    y: height - pad - ((position[1] + limit) / (2 * limit)) * (height - 2 * pad),
  };
}

function sensorRadius(width, height) {
  const span = Math.min(width, height) - 72;
  return (state.replay.world.sensor_range / (state.replay.world.limit * 2)) * span;
}

function line(parent, from, to, className) {
  parent.append(svg("line", { x1: from.x, y1: from.y, x2: to.x, y2: to.y, class: className }));
}

function label(parent, at, text, className = "", anchor = "start") {
  parent.append(svg("text", { x: at.x, y: at.y, class: className, "text-anchor": anchor }, text));
}

function addGrid(canvas, width, height) {
  for (let value = -1; value <= 1; value += 1) {
    const vertical = point([value, 0], width, height).x;
    const horizontal = point([0, value], width, height).y;
    canvas.append(svg("line", { x1: vertical, y1: 0, x2: vertical, y2: height, class: "grid-line" }));
    canvas.append(svg("line", { x1: 0, y1: horizontal, x2: width, y2: horizontal, class: "grid-line" }));
  }
}

function addHistory(canvas, width, height) {
  const points = state.replay.frames.slice(0, state.tick + 1)
    .map((frame) => point(frame.ground_truth.target, width, height))
    .map((position) => `${position.x},${position.y}`).join(" ");
  canvas.append(svg("polyline", { points, class: "history" }));
}

function addAgent(canvas, role, frame, width, height) {
  const agent = frame.agents[role];
  const at = point(agent.position, width, height);
  const radius = sensorRadius(width, height);
  const group = svg("g", { class: `agent-hit ${role}`, tabindex: "0", role: "button", "aria-label": `Inspect ${agent.label}` });
  group.addEventListener("click", () => select(role));
  group.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") select(role); });
  group.append(svg("circle", { cx: at.x, cy: at.y, r: radius, class: `fov ${role}` }));
  if (role === "sender") {
    group.append(svg("polygon", { points: `${at.x},${at.y - 10} ${at.x - 9},${at.y + 8} ${at.x + 9},${at.y + 8}`, class: "agent sender" }));
  } else {
    group.append(svg("polygon", { points: `${at.x},${at.y - 10} ${at.x + 10},${at.y} ${at.x},${at.y + 10} ${at.x - 10},${at.y}`, class: "agent receiver" }));
  }
  label(group, { x: at.x, y: at.y - radius - 10 }, `${agent.label} · ${agent.visible ? "SEES TARGET" : "TARGET HIDDEN"}`, "small-label", "middle");
  canvas.append(group);
  return at;
}

function addTarget(canvas, frame, width, height) {
  const at = point(frame.ground_truth.target, width, height);
  const next = point(frame.ground_truth.target_next, width, height);
  const group = svg("g", { class: "target-hit", tabindex: "0", role: "button", "aria-label": "Inspect ground-truth target" });
  group.addEventListener("click", () => select("target"));
  group.append(svg("circle", { cx: at.x, cy: at.y, r: 8, class: "target" }));
  group.append(svg("circle", { cx: next.x, cy: next.y, r: 7, class: "truth-next" }));
  group.append(svg("circle", { cx: next.x, cy: next.y, r: 2.5, fill: "var(--truth)" }));
  canvas.append(group);
  return { at, next };
}

function addBelief(canvas, frame, width, height) {
  const belief = point(frame.agents.receiver.belief_target, width, height);
  const group = svg("g", { class: "prediction-hit", tabindex: "0", role: "button", "aria-label": "Inspect Agent B belief" });
  group.addEventListener("click", () => select("belief"));
  group.append(svg("circle", { cx: belief.x, cy: belief.y, r: 7, class: "belief" }));
  canvas.append(group);
  return belief;
}

function addPrediction(canvas, origin, prediction, truth, width, height, kind, text) {
  const predicted = point(prediction, width, height);
  const trueNext = point(truth, width, height);
  line(canvas, origin, predicted, `prediction-path ${kind}`);
  line(canvas, predicted, trueNext, `error-line ${kind}`);
  const group = svg("g", { class: "prediction-hit", tabindex: "0", role: "button", "aria-label": `Inspect ${text}` });
  group.addEventListener("click", () => select(kind === "before" ? "before" : "after"));
  if (kind === "before") {
    group.append(svg("line", { x1: predicted.x - 7, y1: predicted.y - 7, x2: predicted.x + 7, y2: predicted.y + 7, class: "prediction-before" }));
    group.append(svg("line", { x1: predicted.x + 7, y1: predicted.y - 7, x2: predicted.x - 7, y2: predicted.y + 7, class: "prediction-before" }));
  } else {
    group.append(svg("circle", { cx: predicted.x, cy: predicted.y, r: 9, class: "prediction-after" }));
  }
  canvas.append(group);
}

function addMessage(canvas, from, to, methodFrame, width, height) {
  if (!methodFrame.message.sent) return;
  const group = svg("g", { class: "message-hit", tabindex: "0", role: "button", "aria-label": "Inspect message from Agent A to Agent B" });
  group.addEventListener("click", () => select("message"));
  const start = { x: from.x + 13, y: from.y };
  const end = { x: to.x - 13, y: to.y };
  line(group, start, end, "message-link");
  const packet = svg("rect", { x: -6, y: -5, width: 12, height: 10, rx: 2, class: "packet" });
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches || !state.playing) {
    packet.setAttribute("x", (start.x + end.x) / 2 - 6);
    packet.setAttribute("y", (start.y + end.y) / 2 - 5);
  } else {
    packet.append(svg("animateMotion", { dur: "1.1s", repeatCount: "indefinite", path: `M ${start.x} ${start.y} L ${end.x} ${end.y}` }));
  }
  group.append(packet);
  label(group, { x: (start.x + end.x) / 2 - 35, y: (start.y + end.y) / 2 - 12 }, `${methodFrame.message.payload_bytes} BYTES`, "small-label");
  canvas.append(group);
}

function renderPanel(methodId, side) {
  const frame = currentFrame();
  const method = methodFrame(methodId);
  const panel = document.createElement("section");
  panel.className = "world-panel";
  panel.dataset.guide = "world";
  const title = document.createElement("div");
  title.className = "panel-heading";
  title.textContent = methodId === "none" ? "WITHOUT COMMUNICATION" : methodDefinition(methodId).label;
  panel.append(title);
  const key = document.createElement("div");
  key.className = "world-key";
  key.innerHTML = methodId === "none"
    ? "<span>● truth</span><span>◌ B belief</span><span>× B alone</span>"
    : "<span>● truth</span><span>◌ B belief</span><span>○ after message</span>";
  panel.append(key);

  const width = 720;
  const height = window.innerWidth < 720 ? 360 : window.innerWidth < 1040 ? 430 : 510;
  const canvas = svg("svg", { class: "world-svg", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${title.textContent}, recorded tick ${state.tick}` });
  canvas.append(svg("title", {}, "Recorded world with agent fields of view and receiver prediction"));
  canvas.append(svg("desc", {}, "Solid target is ground truth. Dashed circles are sensor ranges. Prediction markers show the receiver before and after communication."));
  addGrid(canvas, width, height);
  addHistory(canvas, width, height);
  const senderAt = addAgent(canvas, "sender", frame, width, height);
  const receiverAt = addAgent(canvas, "receiver", frame, width, height);
  const target = addTarget(canvas, frame, width, height);
  const belief = addBelief(canvas, frame, width, height);
  if (methodId === "none") {
    addPrediction(canvas, belief, method.receiver_prediction_before, frame.ground_truth.target_next, width, height, "before", "B ALONE");
  } else {
    if (!state.compare && side === "selected") addPrediction(canvas, belief, method.receiver_prediction_before, frame.ground_truth.target_next, width, height, "before", "BEFORE");
    addPrediction(canvas, belief, method.receiver_prediction_after, frame.ground_truth.target_next, width, height, "after", "AFTER MESSAGE");
    addMessage(canvas, senderAt, receiverAt, method, width, height);
  }
  panel.append(canvas);
  return panel;
}

function renderWorld() {
  els["world-grid"].replaceChildren();
  els["world-grid"].classList.toggle("single", !state.compare);
  if (state.compare) els["world-grid"].append(renderPanel(state.reference, "reference"));
  els["world-grid"].append(renderPanel(state.method, "selected"));
  applyGuideFocus();
}

function renderStatus() {
  const frame = currentFrame();
  const method = methodFrame();
  const reference = methodFrame(state.reference);
  const noMessageOutcome = method.improvement_mae > 0.0005 ? "improved" : method.improvement_mae < -0.0005 ? "worsened" : "unchanged";
  const difference = reference.error_after_distance - method.error_after_distance;
  const comparisonOutcome = difference > 0.0005 ? "lower" : difference < -0.0005 ? "higher" : "the same";
  const comparisonText = comparisonOutcome === "the same"
    ? `${methodDefinition().label} has the same spatial miss as ${methodDefinition(state.reference).label}`
    : `${methodDefinition().label} has ${comparisonOutcome} spatial miss than ${methodDefinition(state.reference).label}`;
  const resultText = state.compare && state.reference !== "none"
    ? comparisonText
    : `${methodDefinition().label} ${noMessageOutcome} B's prediction`;
  const resultClass = state.compare && state.reference !== "none"
    ? comparisonOutcome === "lower" ? "result" : "warning"
    : noMessageOutcome === "improved" ? "result" : "warning";
  els["status-strip"].innerHTML = `
    <span class="status-chip sender">A ${frame.agents.sender.visible ? "sees the target" : "cannot see the target"}</span>
    <span class="status-chip receiver">B ${frame.agents.receiver.visible ? "sees the target" : "cannot see the target"}</span>
    <span class="status-chip ${resultClass}">${resultText}</span>`;
  const senderSees = frame.agents.sender.visible;
  const receiverSees = frame.agents.receiver.visible;
  if (senderSees && !receiverSees) els["tick-state"].textContent = "A knows something B cannot see";
  else if (!senderSees && receiverSees) els["tick-state"].textContent = "B already sees the target; A does not";
  else if (senderSees && receiverSees) els["tick-state"].textContent = "Both agents see the target";
  else els["tick-state"].textContent = "Neither agent sees the target";
}

function renderTrace() {
  const stages = ["world", "observation", "belief", "prediction", "message", "fusion", "updated"];
  const activeIndex = Math.min(stages.length - 1, Math.floor(state.phase * stages.length));
  document.querySelectorAll("[data-stage]").forEach((button, index) => {
    button.classList.toggle("active", index === activeIndex);
    button.classList.toggle("passed", index < activeIndex);
  });
}

function fact(label, value, className = "") {
  return `<div class="fact ${className}"><span>${label}</span><strong>${value}</strong></div>`;
}

function channelStrip(values) {
  const max = Math.max(...values.map((value) => Math.abs(value)), 0.0001);
  return `<div class="channel-strip" aria-label="Absolute activity of unnamed learned channels">${values.map((value, index) => `<i title="channel ${index + 1}: ${number(value)}" style="height:${3 + Math.abs(value) / max * 31}px"></i>`).join("")}</div>`;
}

function scenarioOutcomeSummary() {
  const relevant = state.replay.frames.filter((frame) =>
    state.replay.metadata.scenario === "Receiver already sees"
      ? frame.agents.receiver.visible && !frame.agents.sender.visible
      : frame.information_gap
  );
  const counts = { improved: 0, worsened: 0, unchanged: 0 };
  relevant.forEach((frame) => {
    const [outcome] = outcomeFor(frame.methods[state.method].improvement_mae);
    counts[outcome] += 1;
  });
  return `${counts.improved} helped · ${counts.worsened} hurt · ${counts.unchanged} same`;
}

function renderInspector() {
  const frame = currentFrame();
  const method = methodFrame();
  const definition = methodDefinition();
  const sender = frame.agents.sender;
  const receiver = frame.agents.receiver;
  els.inspector.hidden = false;
  let title = "";
  let content = "";
  let advanced = "";

  if (state.selected === "representation") {
    title = "Two separate learned states";
    content = fact("A state", `${sender.world_state.length} learned values`) + fact("B state", `${receiver.world_state.length} learned values`) + fact("Semantic probes", "Not available");
    advanced = `A channel magnitudes${channelStrip(sender.world_state)}B channel magnitudes${channelStrip(receiver.world_state)}Bars show absolute activity only. They do not mean position, velocity, or another human concept.`;
  } else if (state.selected === "sender") {
    title = "Agent A · sender";
    content = fact("Sensor", sender.visible ? "Target visible" : "Target hidden") + fact("Current target observation", sender.observed_target ? vector(sender.observed_target) : "None") + fact("Internal state", `${state.replay.representation.local_world_state_values} learned values`);
    advanced = `observation [7] = ${vector(sender.observation)}<br>belief target = ${vector(sender.belief_target)}<br>local model target projection = ${vector(sender.local_model_target_projection)}<br>learned state [64] = ${vector(sender.world_state)}<br><br>No semantic probe exists, so the 64 learned values are not assigned human meanings.`;
  } else if (state.selected === "receiver" || state.selected === "belief") {
    title = "Agent B · receiver";
    content = fact("Sensor", receiver.visible ? "Target visible" : "Target hidden") + fact("Last-known target", vector(receiver.belief_target)) + fact("Prediction alone", vector(method.receiver_prediction_before)) + fact("After message", vector(method.receiver_prediction_after));
    advanced = `observation [7] = ${vector(receiver.observation)}<br>local model target projection = ${vector(receiver.local_model_target_projection)}<br>learned state [64] = ${vector(receiver.world_state)}<br>receiver context [9] = observation [7] + last-known target [2]`;
  } else if (state.selected === "target") {
    title = "Ground-truth target";
    content = fact("Current position", vector(frame.ground_truth.target)) + fact("Velocity", vector(frame.ground_truth.target_velocity)) + fact("Next position", vector(frame.ground_truth.target_next));
    advanced = `Diagnostic simulator truth. It is used for evaluation and is not part of either agent's local observation.`;
  } else if (state.selected === "before") {
    title = "B predicts without a message";
    content = fact("Prediction", vector(method.receiver_prediction_before)) + fact("True next position", vector(frame.ground_truth.target_next)) + fact("Spatial miss", number(method.error_before_distance));
    advanced = `coordinate MAE = ${number(method.error_before_mae)}<br>This is the unchanged-world counterfactual used in both lanes.`;
  } else if (state.selected === "after") {
    const quality = method.improvement_mae >= 0 ? "improved" : "worse";
    title = "B predicts after fusion";
    content = fact("Updated prediction", vector(method.receiver_prediction_after)) + fact("Spatial miss", number(method.error_after_distance), quality) + fact("MAE change", `${method.improvement_mae >= 0 ? "−" : "+"}${number(Math.abs(method.improvement_mae))}`, quality);
    advanced = `coordinate MAE before = ${number(method.error_before_mae)}<br>coordinate MAE after = ${number(method.error_after_mae)}<br>The receiver's recurrent GRU state is not rewritten; the implemented fusion head produces an updated next-position prediction.`;
  } else {
    title = `Message A → B · ${definition.label}`;
    const improvement = method.improvement_mae;
    const quality = improvement > 0.0005 ? "improved" : improvement < -0.0005 ? "worse" : "unchanged";
    const reference = methodFrame(state.reference);
    const referenceFact = state.compare && state.reference !== "none"
      ? fact(`Compared with ${methodDefinition(state.reference).label}`, `${number(Math.abs(reference.error_after_distance - method.error_after_distance))} ${method.error_after_distance <= reference.error_after_distance ? "closer" : "farther"}`)
      : "";
    content = fact("Payload", `${method.message.payload_bytes} bytes`) + fact("No-message miss", number(method.error_before_distance)) + fact("Selected miss", number(method.error_after_distance), quality) + fact("Result", quality === "improved" ? "Helped" : quality === "worse" ? "Hurt" : "No clear change", quality) + referenceFact + fact("Relevant ticks", scenarioOutcomeSummary());
    const learned = ["full", "bottleneck", "conditioned"].includes(state.method);
    advanced = `${definition.description}<br>message [${method.message.values.length}] = ${vector(method.message.values)}${learned ? channelStrip(method.message.values) + "Channel bars show magnitude only, not semantics." : ""}<br><br>${state.method === "conditioned" ? state.replay.metadata.receiver_context_assumption : ""}`;
  }
  advanced += `<br><br>Seed ${state.replay.metadata.seed} · validation episode ${state.replay.metadata.episode} · source tick ${frame.source_tick}<br>Trajectory (observations and world truth): ${state.replay.metadata.source_trajectory}<br>Checkpoint (trained model weights): ${state.replay.metadata.source_checkpoint}<br>Metrics (whole evaluation, not this replay window): ${state.replay.metadata.source_metrics}<br>Export source commit: ${state.replay.metadata.source_git_commit}`;
  els["inspector-title"].textContent = title;
  els["inspector-content"].innerHTML = content;
  els["advanced-content"].innerHTML = advanced;
}

function select(selected) {
  state.selected = selected;
  renderInspector();
}

function renderTimeline() {
  els.timeline.value = state.tick;
  els.timeline.max = state.replay.frames.length - 1;
  els.time.textContent = `t = ${number(currentFrame().time_s, 1)} s`;
  els.play.textContent = state.playing ? "Ⅱ" : "▶";
  els.play.setAttribute("aria-label", state.playing ? "Pause" : "Play");
  renderOutcomeTrack();
}

function outcomeFor(improvement) {
  if (improvement > 0.0005) return ["improved", "+", "helped"];
  if (improvement < -0.0005) return ["worsened", "−", "hurt"];
  return ["unchanged", "·", "made no clear change to"];
}

function renderOutcomeTrack() {
  els["outcome-track"].replaceChildren();
  state.replay.frames.forEach((frame, index) => {
    const improvement = frame.methods[state.method].improvement_mae;
    const [className, symbol, verb] = outcomeFor(improvement);
    const button = document.createElement("button");
    button.type = "button";
    button.className = `outcome-tick ${className}${index === state.tick ? " selected" : ""}`;
    button.textContent = symbol;
    button.title = `t = ${number(frame.time_s, 1)} s: message ${verb} B's prediction`;
    button.setAttribute("aria-label", button.title);
    button.setAttribute("aria-pressed", String(index === state.tick));
    button.addEventListener("click", () => {
      state.playing = false;
      setTick(index);
    });
    els["outcome-track"].append(button);
  });
}

function render() {
  if (!state.replay) return;
  els.compare.textContent = state.compare ? "Compare on" : "Compare off";
  els.compare.setAttribute("aria-pressed", String(state.compare));
  els.reference.disabled = !state.compare;
  renderWorld();
  renderStatus();
  renderTrace();
  renderTimeline();
  renderInspector();
}

function setTick(next) {
  const length = state.replay.frames.length;
  state.tick = (next + length) % length;
  state.phase = 0;
  render();
}

function togglePlay() {
  state.playing = !state.playing;
  state.lastTime = performance.now();
  render();
}

function applyGuideFocus() {
  document.querySelectorAll(".guide-focus").forEach((node) => node.classList.remove("guide-focus"));
  if (state.guideStep < 0) return;
  const key = guideSteps()[state.guideStep][0];
  let target;
  if (key === "world") target = els["world-grid"];
  else if (key === "sensors") target = document.querySelector(".fov.receiver")?.parentElement;
  else if (key === "belief") target = document.querySelector(".belief")?.parentElement;
  else if (key === "before") target = document.querySelector(".prediction-before")?.parentElement;
  else if (key === "sender") target = document.querySelector(".agent.sender")?.parentElement;
  else if (key === "message") target = document.querySelector(".message-hit");
  else target = document.querySelector(".prediction-after")?.parentElement;
  target?.classList.add("guide-focus");
}

function renderGuide() {
  if (state.guideStep < 0) {
    els["guide-callout"].hidden = true;
    applyGuideFocus();
    return;
  }
  state.playing = false;
  state.compare = state.guideStep === 6 || state.compare;
  els.compare.setAttribute("aria-pressed", String(state.compare));
  const steps = guideSteps();
  const [, title, copy] = steps[state.guideStep];
  els["guide-count"].textContent = `${state.guideStep + 1} / ${steps.length}`;
  els["guide-title"].textContent = title;
  els["guide-copy"].textContent = copy;
  els["guide-next"].textContent = state.guideStep === steps.length - 1 ? "Done" : "Next";
  els["guide-callout"].hidden = false;
  render();
}

function bindEvents() {
  els.scenario.addEventListener("change", (event) => loadReplay(event.target.value));
  els.method.addEventListener("change", (event) => { state.method = event.target.value; state.selected = "message"; render(); });
  els.reference.addEventListener("change", (event) => { state.reference = event.target.value; render(); });
  els.compare.addEventListener("click", () => { state.compare = !state.compare; els.compare.setAttribute("aria-pressed", String(state.compare)); render(); });
  els.play.addEventListener("click", togglePlay);
  els.restart.addEventListener("click", () => setTick(0));
  els.previous.addEventListener("click", () => setTick(state.tick - 1));
  els.next.addEventListener("click", () => setTick(state.tick + 1));
  els.timeline.addEventListener("input", (event) => { state.playing = false; setTick(Number(event.target.value)); });
  els["close-inspector"].addEventListener("click", () => { els.inspector.hidden = true; });
  els.guide.addEventListener("click", () => {
    state.guideStep = 0;
    state.reference = "none";
    els.reference.value = state.reference;
    if (state.replay.metadata.scenario === "Receiver already sees") state.tick = failureFocusTick();
    renderGuide();
  });
  els["guide-next"].addEventListener("click", () => {
    const steps = guideSteps();
    state.guideStep = state.guideStep >= steps.length - 1 ? -1 : state.guideStep + 1;
    renderGuide();
  });
  document.querySelectorAll("[data-stage]").forEach((button) => button.addEventListener("click", () => {
    const selections = { world: "target", observation: "sender", belief: "representation", prediction: "before", message: "message", fusion: "receiver", updated: "after" };
    select(selections[button.dataset.stage]);
  }));
  window.addEventListener("keydown", (event) => {
    if (["SELECT", "INPUT", "BUTTON", "SUMMARY"].includes(document.activeElement?.tagName)) return;
    if (event.code === "Space") { event.preventDefault(); togglePlay(); }
    else if (event.key === "ArrowLeft") setTick(state.tick - 1);
    else if (event.key === "ArrowRight") setTick(state.tick + 1);
    else if (event.key === "Home") setTick(0);
    else if (event.key.toLowerCase() === "c") { state.compare = !state.compare; els.compare.setAttribute("aria-pressed", String(state.compare)); render(); }
    else if (event.key === "Escape") { state.guideStep = -1; els.inspector.hidden = true; renderGuide(); }
  });
  window.addEventListener("resize", renderWorld);
}

function animate(now) {
  if (state.playing && state.replay) {
    const elapsed = now - state.lastTime;
    state.phase = Math.min(0.999, elapsed / 1800);
    renderTrace();
    if (elapsed >= 1800) {
      state.lastTime = now;
      setTick(state.tick + 1);
    }
  }
  requestAnimationFrame(animate);
}

async function start() {
  bindEvents();
  await loadReplay(els.scenario.value);
  requestAnimationFrame(animate);
}

function failureFocusTick() {
  const index = state.replay.frames.findIndex((frame) =>
    frame.agents.receiver.visible && frame.methods.conditioned.improvement_mae < -0.0005
  );
  return index >= 0 ? index : 0;
}

async function loadReplay(scenarioId) {
  try {
    els.loading.hidden = false;
    els.error.hidden = true;
    const dataUrl = SCENARIOS[scenarioId];
    if (!dataUrl) throw new Error(`Unknown scenario: ${scenarioId}`);
    const response = await fetch(dataUrl);
    if (!response.ok) throw new Error(`Replay artifact could not be loaded (${response.status}).`);
    const replay = await response.json();
    if (replay.schema !== "predictive-comm-replay/v1") throw new Error(`Unsupported replay schema: ${replay.schema}`);
    state.replay = replay;
    document.getElementById("replay-source").textContent = `Displayed data: validation episode ${replay.metadata.episode}, source ticks ${replay.metadata.source_tick_start}–${replay.metadata.source_tick_end}, seed ${replay.metadata.seed}. Replay file: demo/${dataUrl}. Open “Actual values and provenance” below the scene for the trajectory, trained weights and evaluation files.`;
    const isFailureCase = replay.metadata.scenario === "Receiver already sees";
    state.tick = isFailureCase ? failureFocusTick() : 0;
    state.playing = !isFailureCase;
    state.guideStep = -1;
    state.selected = "message";
    state.lastTime = performance.now();
    els.method.replaceChildren();
    els.reference.replaceChildren();
    replay.methods.forEach((method) => {
      const option = document.createElement("option");
      option.value = method.id;
      option.textContent = `${method.label} · ${method.payload_bytes} B`;
      option.selected = method.id === state.method;
      els.method.append(option);
      const referenceOption = option.cloneNode(true);
      referenceOption.selected = method.id === state.reference;
      els.reference.append(referenceOption);
    });
    els.loading.hidden = true;
    render();
  } catch (error) {
    els.loading.hidden = true;
    els.error.hidden = false;
    els.error.textContent = error instanceof Error ? error.message : String(error);
  }
}

start();
