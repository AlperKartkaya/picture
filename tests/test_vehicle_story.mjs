import assert from 'node:assert/strict';
import { BLOCKER, CHAPTERS, DURATION, MESSAGE_TIME, chapterAt, embedding, formatTime, narrativeFor, occluded, storyAt } from '../demo/story-state.mjs';

assert.equal(chapterAt(0), 0);
for (const [i, chapter] of CHAPTERS.entries()) assert.equal(chapterAt(chapter.start), i);
assert.equal(storyAt(-5).time, 0);
assert.equal(storyAt(100).time, DURATION);
assert.equal(storyAt(NaN).time, 0);
assert.equal(occluded({ x: -10, z: 2.1 }, { x: -1.8, z: -4.05 }), true);
assert.equal(occluded({ x: 2.1, z: -9 }, { x: -1.8, z: -4.05 }), false);
assert.equal(occluded({ x: BLOCKER.x, z: -8 }, { x: BLOCKER.x, z: 8 }), true);
assert.equal(occluded({ x: 8, z: -8 }, { x: 8, z: 8 }), false);
assert.equal(occluded({ x: -10, z: 8 }, { x: 10, z: 8 }), false);
assert.equal(occluded({ x: -10, z: 2.1 }, { x: -1.8, z: -4.05 }, { ...BLOCKER, z: -20 }), false);
assert.equal(storyAt(MESSAGE_TIME - .01).received, false);
assert.equal(storyAt(MESSAGE_TIME).received, true);
assert.equal(storyAt(0).needsTrack, false); // Future track has not yet reached A's route.
for (const time of [2, 4.5, 7, 9]) {
  const frame = storyAt(time);
  assert.equal(frame.visibleA, false);
  assert.equal(frame.visibleB, true);
  assert.equal(frame.needsTrack, true);
  assert.deepEqual(frame.packet, [frame.pedestrian.x, frame.pedestrian.z, frame.pedestrian.vx, frame.pedestrian.vz]);
  assert.equal(frame.packet.length * Float32Array.BYTES_PER_ELEMENT, 16);
  assert.deepEqual(frame.a, storyAt(2).a); // Tour holds the exact observation fixed.
}
for (const time of [11.5, 13, 15]) {
  const withMessage = storyAt(time, true), withoutMessage = storyAt(time, false);
  for (const field of ['a', 'b', 'pedestrian', 'future', 'simulationTime', 'embeddingB']) assert.deepEqual(withMessage[field], withoutMessage[field]);
  assert.equal(withMessage.received, true);
  assert.equal(withoutMessage.received, false);
  assert.equal(withMessage.prediction.crossingKnown, true);
  assert.equal(withoutMessage.prediction.crossingKnown, withoutMessage.visibleA);
  if (!withMessage.visibleA) assert.notDeepEqual(withMessage.embeddingA, withoutMessage.embeddingA);
  assert.deepEqual(withoutMessage.embeddingA, withoutMessage.embeddingALocal);
}
const latent = embedding([1, 0, 1, 0, 1, 1, -.09, -.2, 0, .65, 1, .6]);
assert.equal(latent.length, 16);
assert(latent.every(value => Number.isFinite(value) && Math.abs(value) <= 1));
assert.deepEqual(latent, embedding([1, 0, 1, 0, 1, 1, -.09, -.2, 0, .65, 1, .6]));
console.log('Vehicle story: chapter boundaries, geometric visibility, predictive selection, embeddings and same-world fusion passed.');

assert.equal(DURATION, 18);
assert.equal(formatTime(14.9), '00:14');
assert.equal(formatTime(15), '00:15');
assert.equal(formatTime(18), '00:18');
assert.equal(formatTime(64), '00:18');
assert.equal(narrativeFor(storyAt(11.5, false)).title, 'A still misses the pedestrian.');
assert.equal(narrativeFor(storyAt(9, false)).title, 'No heads-up this time.');
assert.equal(narrativeFor(storyAt(11.5, true)).title, CHAPTERS[5].title);

for (const time of [9, 11.5]) assert.equal(narrativeFor(storyAt(time, false)).label, CHAPTERS[storyAt(time).chapter].label);

assert.deepEqual(CHAPTERS.map(chapter => chapter.start), [0, 2, 4.5, 7, 9, 11.5]);
assert.equal(storyAt(11).brakingA, false);
assert.equal(storyAt(13).brakingA, true);
assert(storyAt(15).a.vx < storyAt(12).a.vx);
assert.equal(storyAt(15).chapter, 5);

const ending = storyAt(DURATION);
assert.equal(ending.a.vx, 0);
assert(ending.pedestrian.z > ending.a.z);
assert(ending.pedestrian.x - (ending.a.x + 2.2) >= .59);
assert.equal(ending.brakingA, true);
assert.equal(ending.visibleA, true);
for (const time of [11.499, 12, 13, 15, 17.9]) {
  assert(Math.abs(storyAt(time + .001).a.x - storyAt(time).a.x) < .002);
}

assert.equal(narrativeFor(storyAt(18, false)).title, 'The pedestrian comes into view.');
assert.equal(narrativeFor(storyAt(18, false)).copy, 'A now sees the pedestrian directly. No message was received.');
