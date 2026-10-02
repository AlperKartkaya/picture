// A deterministic teaching model, not a trained autonomous-driving model.
export const DURATION = 64;
export const CHAPTERS = [
  { start: 0, label: 'A shared world', title: 'One street. Two different worlds.', copy: 'Traffic flows. Each vehicle builds a representation from its own view.' },
  { start: 8, label: 'Vehicle A', title: 'A cannot see around the van.', copy: 'Road, signal, route. But a pedestrian is hidden. An embedding cannot encode an observation A never received.' },
  { start: 19, label: 'Vehicle B', title: 'B sees what A is missing.', copy: 'From the other approach, B observes the pedestrian’s position and motion. Its local world representation is different.' },
  { start: 30, label: 'Predict a need', title: 'Not everything. Just what matters next.', copy: 'B projects the pedestrian’s motion into A’s route. That overlap selects a useful part of B’s representation.' },
  { start: 39, label: 'B → A', title: 'A small message. A wider view.', copy: 'B sends the selected position and velocity, not its entire world. The moving signal explains the transfer; it is not radio latency.' },
  { start: 49, label: 'A updates', title: 'The world did not change. A’s belief did.', copy: 'A fuses the remote track, predicts the crossing, and illustrates a more cautious path. Toggle the message to compare the same world.' },
];
export const BLOCKER = { x: -5, z: -1.2, halfX: 2.4, halfZ: 1.15 };
export const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
export function chapterAt(time) {
  return CHAPTERS.findLastIndex(chapter => time >= chapter.start);
}
// Segment/axis-aligned rectangle clipping; a shared boundary for both vehicles.
export function occluded(from, to, box = BLOCKER) {
  let enter = 0, exit = 1;
  for (const [axis, half] of [['x', 'halfX'], ['z', 'halfZ']]) {
    const delta = to[axis] - from[axis];
    const low = box[axis] - box[half], high = box[axis] + box[half];
    if (Math.abs(delta) < 1e-9) {
      if (from[axis] < low || from[axis] > high) return false;
    } else {
      const a = (low - from[axis]) / delta, b = (high - from[axis]) / delta;
      enter = Math.max(enter, Math.min(a, b));
      exit = Math.min(exit, Math.max(a, b));
      if (enter > exit) return false;
    }
  }
  return exit > 0 && enter < 1;
}
export function embedding(features) {
  // Fixed projection mixes components. No cell has a named semantic meaning.
  return Array.from({ length: 16 }, (_, i) => Math.tanh(features.reduce(
    (sum, value, j) => sum + value * Math.sin((i + 1) * (j + 1) * 1.7) / 4, 0)));
}
export function storyAt(seconds, communication = true) {
  const time = clamp(Number.isFinite(seconds) ? seconds : 0, 0, DURATION);
  const chapter = chapterAt(time);
  // ponytail: one frozen observation during the camera tour; use recorded driving episodes before making research claims.
  const simulationTime = time < 8 ? time / 8 * 3 : time < 49 ? 3 : 3 + (time - 49) / 15 * 3.5;
  const a = { x: -13 + simulationTime, z: 2.1, vx: 1, vz: 0 };
  const b = { x: 2.1, z: -12 + simulationTime, vx: 0, vz: 1 };
  const pedestrian = { x: -1.8, z: -6 + simulationTime * .65, vx: 0, vz: .65 };
  const visibleA = !occluded(a, pedestrian);
  const visibleB = !occluded(b, pedestrian);
  const horizon = 12;
  const future = { x: pedestrian.x + pedestrian.vx * horizon, z: pedestrian.z + pedestrian.vz * horizon };
  const needsTrack = !visibleA && visibleB && pedestrian.z < a.z && future.z >= a.z && pedestrian.x > a.x;
  const packet = needsTrack ? [pedestrian.x, pedestrian.z, pedestrian.vx, pedestrian.vz] : [];
  const received = communication && time >= 47 && packet.length > 0;
  const features = (ego, visible, remote = false) => [ego.x / 20, ego.z / 20, ego.vx, ego.vz,
    1, 1, ...(visible || remote ? [pedestrian.x / 20, pedestrian.z / 20, pedestrian.vx, pedestrian.vz] : [0, 0, 0, 0]),
    Number(visible || remote), horizon / 20];
  return { time, chapter, simulationTime, a, b, pedestrian, future, visibleA, visibleB, needsTrack,
    packet, received, communication, embeddingA: embedding(features(a, visibleA, received)),
    embeddingALocal: embedding(features(a, visibleA)), embeddingB: embedding(features(b, visibleB)),
    prediction: { crossingKnown: visibleA || received, stopX: visibleA || received ? -4.2 : 4.5 } };
}

export function formatTime(time) {
  const seconds = Math.floor(clamp(time, 0, DURATION));
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
}
export function narrativeFor(frame) {
  if (!frame.communication && frame.chapter === 4) return {
    ...CHAPTERS[frame.chapter],
    title: 'The message is withheld.',
    copy: 'B selects the relevant track, but the communication path is off. A receives nothing. The world and observation time stay the same.',
  };
  if (!frame.communication && frame.chapter === 5) return {
    ...CHAPTERS[frame.chapter],
    title: 'Without the message, A still cannot see it.',
    copy: 'Same pedestrian. Same world. A keeps only its local representation; the hidden crossing remains unknown to its predictor.',
  };
  return CHAPTERS[frame.chapter];
}
