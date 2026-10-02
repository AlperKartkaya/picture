// A deterministic teaching model, not a trained autonomous-driving model.
export const DURATION = 18;
export const RECORDED_END = 15;
export const MESSAGE_TIME = 10.8;
export const CHAPTERS = [
  { start: 0, label: 'One street', title: 'Same street. Different views.', copy: 'Each car sees only part of the street.' },
  { start: 2, label: 'A’s view', title: 'A misses the pedestrian.', copy: 'The van blocks A’s view of someone approaching the road.' },
  { start: 4.5, label: 'B’s view', title: 'B can see them.', copy: 'From the other side, B sees the pedestrian moving toward the crossing.' },
  { start: 7, label: 'What matters', title: 'Share what A is missing.', copy: 'B picks the information that could help A look ahead.' },
  { start: 9, label: 'B → A', title: 'A heads-up from B.', copy: 'A small message carries B’s information to A.' },
  { start: 11.5, label: 'A updates', title: 'Now A can look ahead.', copy: 'A adds B’s information to its picture of the street.' },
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
// Shared display-only cubic stop; no driving policy is introduced.
export function stoppingPose(actor, target, seconds, duration, rate = 1) {
  const u = clamp(seconds / duration, 0, 1);
  const pose = { ...actor };
  for (const [axis, velocity] of [['x', 'vx'], ['z', 'vz']]) {
    const distance = target[axis] - actor[axis];
    const entry = actor[velocity] * rate;
    pose[axis] = actor[axis] + distance * (3 * u * u - 2 * u ** 3)
      + entry * duration * (u ** 3 - 2 * u * u + u);
    pose[velocity] = distance * (6 * u - 6 * u * u) / duration
      + entry * (3 * u * u - 4 * u + 1);
  }
  return pose;
}
// Cubic display motion with matched entry velocity and zero exit velocity.
// This is a scripted illustration, never a learned control or experiment result.
export function crossingEnding(a, b, pedestrian, seconds, duration, rate = 1) {
  const u = clamp(seconds / duration, 0, 1);
  const targetPedestrian = { x: pedestrian.x + pedestrian.vx * rate * duration / 2, z: a.z + .6 };
  const targetA = { x: targetPedestrian.x - 2.8, z: a.z };
  const stoppedA = stoppingPose(a, targetA, seconds, duration, rate);
  const accelerationA = (targetA.x - a.x) * (6 - 12 * u) / duration ** 2
    + a.vx * rate * (6 * u - 4) / duration;
  return { a: stoppedA,
    b: { ...b, x: b.x + b.vx * rate * seconds, z: b.z + b.vz * rate * seconds, vx: b.vx * rate, vz: b.vz * rate },
    pedestrian: stoppingPose(pedestrian, targetPedestrian, seconds, duration, rate),
    brakingA: accelerationA < 0 || u === 1, brakingB: false };
}
export function storyAt(seconds, communication = true) {
  const time = clamp(Number.isFinite(seconds) ? seconds : 0, 0, DURATION);
  const chapter = chapterAt(time);
  // ponytail: one frozen observation during the camera tour; use recorded driving episodes before making research claims.
  const simulationTime = time < CHAPTERS[1].start ? time / CHAPTERS[1].start * 3 : time < CHAPTERS[5].start ? 3 : 3 + time - CHAPTERS[5].start;
  const elapsed = Math.max(0, time - CHAPTERS[5].start);
  const finishDuration = DURATION - CHAPTERS[5].start;
  const startA = { x: -10, z: 2.1, vx: 2 * 5.4 / finishDuration, vz: 0 };
  const startB = { x: 2.1, z: -9, vx: 0, vz: 1 };
  const startPedestrian = { x: -1.8, z: -4.05, vx: 0, vz: .65 };
  const ending = crossingEnding(startA, startB, startPedestrian, elapsed, finishDuration);
  const a = time < CHAPTERS[5].start ? { x: -13 + simulationTime, z: 2.1, vx: 1, vz: 0 } : ending.a;
  const b = time < CHAPTERS[5].start ? startB : ending.b;
  if (time < CHAPTERS[1].start) b.z = -12 + simulationTime;
  const pedestrian = time < CHAPTERS[5].start ? { x: -1.8, z: -6 + simulationTime * .65, vx: 0, vz: .65 } : ending.pedestrian;
  const visibleA = !occluded(a, pedestrian);
  const visibleB = !occluded(b, pedestrian);
  const horizon = 12;
  const future = { x: pedestrian.x + pedestrian.vx * horizon, z: pedestrian.z + pedestrian.vz * horizon };
  const needsTrack = !visibleA && visibleB && pedestrian.z < a.z && future.z >= a.z && pedestrian.x > a.x;
  const packet = time >= CHAPTERS[5].start ? [startPedestrian.x, startPedestrian.z, startPedestrian.vx, startPedestrian.vz]
    : needsTrack ? [pedestrian.x, pedestrian.z, pedestrian.vx, pedestrian.vz] : [];
  const received = communication && time >= MESSAGE_TIME && packet.length > 0;
  const features = (ego, visible, remote = false) => [ego.x / 20, ego.z / 20, ego.vx, ego.vz,
    1, 1, ...(visible || remote ? [pedestrian.x / 20, pedestrian.z / 20, pedestrian.vx, pedestrian.vz] : [0, 0, 0, 0]),
    Number(visible || remote), horizon / 20];
  return { time, chapter, simulationTime, a, b, pedestrian, future, visibleA, visibleB, needsTrack,
    packet, received, communication, brakingA: time >= CHAPTERS[5].start && ending.brakingA, brakingB: false, embeddingA: embedding(features(a, visibleA, received)),
    embeddingALocal: embedding(features(a, visibleA)), embeddingB: embedding(features(b, visibleB)),
    prediction: { crossingKnown: visibleA || received, stopX: visibleA || received ? -4.6 : 4.5 } };
}

export function formatTime(time) {
  const seconds = Math.floor(clamp(time, 0, DURATION));
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
}
export function narrativeFor(frame) {
  if (!frame.communication && frame.chapter === 4) return {
    ...CHAPTERS[frame.chapter],
    title: 'No heads-up this time.',
    copy: 'B has the information, but the message is off. A receives nothing.',
  };
  if (!frame.communication && frame.chapter === 5) return {
    ...CHAPTERS[frame.chapter],
    title: frame.visibleA ? 'The pedestrian comes into view.' : 'A still misses the pedestrian.',
    copy: frame.visibleA ? 'A now sees the pedestrian directly. No message was received.' : 'Without B’s message, the pedestrian is still missing from A’s picture.',
  };
  return CHAPTERS[frame.chapter];
}
