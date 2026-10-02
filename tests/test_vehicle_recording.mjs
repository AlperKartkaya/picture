import assert from 'node:assert/strict';
import test from 'node:test';

import { recordedAt, validateRecording } from '../demo/vehicle-recording.mjs';

const sequence = (length, offset = 0) => Array.from({ length }, (_, index) => offset + index / 10);
const matrix = (rows, columns, offset = 0) => Array.from({ length: rows }, (_, row) => sequence(columns, offset + row));
const forecast = offset => Array.from({ length: 3 }, (_, object) =>
  Array.from({ length: 3 }, (_, horizon) => [offset + object + horizon, offset + object - horizon]));

function fixture() {
  return {
    schema: 'vehicle-predictive-replay/v1',
    metadata: {
      focus_tick: 1,
      focus_object_id: 0,
      seed: 7,
      episode_index: 2,
      episode_seed: 7002,
      scenario: 'occluded_crossing',
      dt: .25,
      sensor_range: 18,
      horizon_seconds: [.5, 1, 2],
      sources: {
        trajectories: { path: 'fixture.npz', sha256: 'a'.repeat(64) },
        checkpoint: { path: 'fixture.pt', sha256: 'b'.repeat(64) },
        predictions: { path: 'fixture-predictions.npz', sha256: 'c'.repeat(64) },
      },
    },
    blocker: { x: -5, z: -1.2, halfX: 2.4, halfZ: 1.15 },
    frames: Array.from({ length: 3 }, (_, tick) => ({
      tick,
      a: { x: -13 + tick, z: 2.1, vx: 1, vz: 0 },
      b: { x: 2.1, z: -12 + tick, vx: 0, vz: 1 },
      objects: Array.from({ length: 3 }, (_, object) => ({
        x: object + tick, z: object - tick, vx: .1 * object, vz: .2, visibleA: object !== 0, visibleB: true,
      })),
      observationA: sequence(16, tick),
      observationB: sequence(16, tick + 1),
      embeddingA: sequence(24, tick + 2),
      embeddingB: sequence(24, tick + 3),
      statesBefore: matrix(3, 16, tick + 4),
      statesAfter: matrix(3, 16, tick + 14),
      statesB: matrix(3, 16, tick + 24),
      predictionsBefore: forecast(tick + 10),
      predictionsAfter: forecast(tick + 1),
      truthFuture: forecast(tick),
      baselinePredictions: forecast(tick + 20),
      message: {
        object_id: 2,
        values: sequence(8, tick),
        forward_bytes: 39,
        context_values: sequence(16, tick + 1),
        context_bytes: 71,
        total_bytes: 110,
      },
    })),
  };
}

test('validates the recorded tensor and wire schema', () => {
  const recording = fixture();
  assert.equal(validateRecording(recording), recording);
  const frame = recordedAt(recording, 10.8, true);
  assert.equal(frame.recorded, true);
  assert.equal(frame.packet.length, 8);
  assert.equal(frame.embeddingALocal.length, 16);
  assert.equal(frame.rawEmbeddingA.length, 24);
  assert.deepEqual(frame.horizonSeconds, [.5, 1, 2]);
  assert.equal(frame.selectedObjectId, 2);
  assert.equal(frame.focusObjectId, 0);
  assert.equal(frame.pedestrian, frame.objects[0]);
  assert.deepEqual(frame.future, { x: 4, z: 0 });
});

test('holds the focus observation during the camera tour and resumes afterward', () => {
  const recording = fixture();
  assert.equal(recordedAt(recording, 0).tick, 0);
  assert.equal(recordedAt(recording, 2).tick, 1);
  assert.equal(recordedAt(recording, 8).tick, 1);
  assert.equal(recordedAt(recording, 11.5).tick, 1);
  assert.equal(recordedAt(recording, 15).tick, 2);
  assert.equal(recordedAt(recording, 15).simulationTime, .5);
});

test('communication toggle changes fusion but not the recorded world or truth', () => {
  const recording = fixture();
  const withMessage = recordedAt(recording, 12, true);
  const withoutMessage = recordedAt(recording, 12, false);
  assert.equal(withMessage.received, true);
  assert.equal(withoutMessage.received, false);
  assert.notDeepEqual(withMessage.embeddingA, withoutMessage.embeddingA);
  for (const key of ['tick', 'objects', 'pedestrian', 'truthFuture', 'a', 'b', 'packet']) {
    assert.deepEqual(withMessage[key], withoutMessage[key]);
  }
  assert.deepEqual(withMessage.activePredictions, withMessage.predictionsAfter);
  assert.deepEqual(withoutMessage.activePredictions, withoutMessage.predictionsBefore);
  assert.deepEqual(withMessage.future, { x: 4, z: 0 });
  assert.deepEqual(withoutMessage.future, { x: 13, z: 9 });
  assert.ok(withMessage.afterADE < withMessage.beforeADE);
});

test('rejects malformed and nonfinite recordings', () => {
  const malformed = fixture();
  malformed.frames[0].statesBefore[0][0] = Number.NaN;
  assert.throws(() => validateRecording(malformed), /finite/);
  const wrongShape = fixture();
  wrongShape.frames[1].message.values.pop();
  assert.throws(() => validateRecording(wrongShape), /length 8/);
  const badBlocker = fixture();
  badBlocker.blocker.halfX = 0;
  assert.throws(() => validateRecording(badBlocker), /positive/);
  const badSources = fixture();
  badSources.metadata.sources.checkpoint.sha256 = 'not-a-hash';
  assert.throws(() => validateRecording(badSources), /SHA-256/);
  const badRange = fixture();
  badRange.metadata.sensor_range = Number.NaN;
  assert.throws(() => validateRecording(badRange), /sensor_range/);
});

test('interpolates display poses without changing recorded evidence', () => {
  const recording = fixture();
  const frame = recordedAt(recording, 1);
  assert.equal(frame.a.x, -12.5);
  assert.equal(frame.objects[0].x, .5);
  assert.equal(frame.simulationTime, .125);
  assert.equal(frame.recordedFrame, recording.frames[0]);
  assert.equal(frame.observationA, recording.frames[0].observationA);
  assert.equal(frame.predictionsBefore, recording.frames[0].predictionsBefore);
  assert.equal(frame.rawEmbeddingA, recording.frames[0].embeddingA);
  const nearBoundary = recordedAt(recording, 1.999);
  const boundary = recordedAt(recording, 2);
  assert(Math.abs(nearBoundary.a.x - boundary.a.x) < .001);
});

test('the last three seconds are an explicit scripted stop, not source evidence', () => {
  const recording = fixture();
  const end = recordedAt(recording, 18);
  assert.equal(end.illustratedEnding, true);
  assert.equal(end.recordedFrame, recording.frames.at(-1));
  assert.equal(end.predictionsAfter, recording.frames.at(-1).predictionsAfter);
  assert.equal(end.a.vx, 0);
  assert.equal(end.brakingA, true);
  assert(end.pedestrian.z > end.a.z);
  assert(end.pedestrian.x - (end.a.x + 2.2) >= .59);
  assert.deepEqual(end.a, recordedAt(recording, 18, false).a);
  assert.deepEqual(end.pedestrian, recordedAt(recording, 18, false).pedestrian);
});

test('real artifact is continuous through tick boundaries and finishes with visible braking', async () => {
  const { readFile } = await import('node:fs/promises');
  const recording = validateRecording(JSON.parse(await readFile(new URL('../demo/data/vehicle-evidence.json', import.meta.url), 'utf8')));
  const original = JSON.stringify(recording);
  for (const time of [0, .99, 1.999, 11.499, 12, 12.999, 14.999, 15, 16, 17.999]) {
    const frame = recordedAt(recording, time);
    const next = recordedAt(recording, time + .001);
    for (const key of ['a', 'b', 'pedestrian']) {
      assert(Math.hypot(next[key].x - frame[key].x, next[key].z - frame[key].z) < .005);
    }
    if (time > 15) {
      assert(next.a.vx < frame.a.vx);
      assert.equal(frame.brakingA, true);
      assert.equal(frame.brakingB, false);
    }
  }
  const final = recordedAt(recording, 18);
  assert.equal(final.a.vx, 0);
  assert.equal(final.visibleA, true);
  assert(final.pedestrian.z > final.a.z);
  assert(final.pedestrian.x - (final.a.x + 2.2) >= .59);
  assert.equal(JSON.stringify(recording), original);
});
