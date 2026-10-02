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
  const frame = recordedAt(recording, 47, true);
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
  assert.equal(recordedAt(recording, 8).tick, 1);
  assert.equal(recordedAt(recording, 35).tick, 1);
  assert.equal(recordedAt(recording, 49).tick, 1);
  assert.equal(recordedAt(recording, 64).tick, 2);
  assert.equal(recordedAt(recording, 64).simulationTime, .5);
});

test('communication toggle changes fusion but not the recorded world or truth', () => {
  const recording = fixture();
  const withMessage = recordedAt(recording, 50, true);
  const withoutMessage = recordedAt(recording, 50, false);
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
