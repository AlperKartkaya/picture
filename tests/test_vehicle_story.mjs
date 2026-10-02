import assert from 'node:assert/strict';
import { BLOCKER, CHAPTERS, DURATION, chapterAt, embedding, formatTime, narrativeFor, occluded, storyAt } from '../demo/story-state.mjs';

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
assert.equal(storyAt(46.9).received, false);
assert.equal(storyAt(47).received, true);
assert.equal(storyAt(0).needsTrack, false); // Future track has not yet reached A's route.
for (const time of [8, 19, 30, 39]) {
  const frame = storyAt(time);
  assert.equal(frame.visibleA, false);
  assert.equal(frame.visibleB, true);
  assert.equal(frame.needsTrack, true);
  assert.deepEqual(frame.packet, [frame.pedestrian.x, frame.pedestrian.z, frame.pedestrian.vx, frame.pedestrian.vz]);
  assert.equal(frame.packet.length * Float32Array.BYTES_PER_ELEMENT, 16);
  assert.deepEqual(frame.a, storyAt(8).a); // Tour holds the exact observation fixed.
}
for (const time of [49, 54, 64]) {
  const withMessage = storyAt(time, true), withoutMessage = storyAt(time, false);
  for (const field of ['a', 'b', 'pedestrian', 'future', 'simulationTime', 'embeddingB']) assert.deepEqual(withMessage[field], withoutMessage[field]);
  assert.equal(withMessage.received, true);
  assert.equal(withoutMessage.received, false);
  assert.equal(withMessage.prediction.crossingKnown, true);
  assert.equal(withoutMessage.prediction.crossingKnown, false);
  assert.notDeepEqual(withMessage.embeddingA, withoutMessage.embeddingA);
  assert.deepEqual(withoutMessage.embeddingA, withoutMessage.embeddingALocal);
}
const latent = embedding([1, 0, 1, 0, 1, 1, -.09, -.2, 0, .65, 1, .6]);
assert.equal(latent.length, 16);
assert(latent.every(value => Number.isFinite(value) && Math.abs(value) <= 1));
assert.deepEqual(latent, embedding([1, 0, 1, 0, 1, 1, -.09, -.2, 0, .65, 1, .6]));
console.log('Vehicle story: chapter boundaries, geometric visibility, predictive selection, embeddings and same-world fusion passed.');

assert.equal(formatTime(59), '00:59');
assert.equal(formatTime(60), '01:00');
assert.equal(formatTime(64), '01:04');
assert.equal(narrativeFor(storyAt(49, false)).title, 'Without the message, A still cannot see it.');
assert.equal(narrativeFor(storyAt(39, false)).title, 'The message is withheld.');
assert.equal(narrativeFor(storyAt(49, true)).title, CHAPTERS[5].title);

for (const time of [39, 49]) assert.equal(narrativeFor(storyAt(time, false)).label, CHAPTERS[storyAt(time).chapter].label);
