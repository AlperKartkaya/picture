import { DURATION, clamp, storyAt } from './story-state.mjs';

const SCHEMA = 'vehicle-predictive-replay/v1';
const HORIZONS = [.5, 1, 2];

function finiteNumber(value, label) {
  if (!Number.isFinite(value)) throw new TypeError(`${label} must be finite`);
}

function vector(value, length, label) {
  if (!Array.isArray(value) || value.length !== length) throw new TypeError(`${label} must have length ${length}`);
  value.forEach((item, index) => finiteNumber(item, `${label}[${index}]`));
}

function matrix(value, rows, columns, label) {
  if (!Array.isArray(value) || value.length !== rows) throw new TypeError(`${label} must have ${rows} rows`);
  value.forEach((row, index) => vector(row, columns, `${label}[${index}]`));
}

function forecasts(value, horizons, label) {
  if (!Array.isArray(value) || value.length !== 3) throw new TypeError(`${label} must have 3 objects`);
  value.forEach((object, index) => matrix(object, horizons, 2, `${label}[${index}]`));
}

export function validateRecording(recording) {
  if (!recording || recording.schema !== SCHEMA) throw new TypeError(`recording schema must be ${SCHEMA}`);
  const { metadata, blocker, frames } = recording;
  if (!metadata || metadata.focus_object_id !== 0) throw new TypeError('metadata.focus_object_id must be 0');
  for (const key of ['focus_tick', 'seed', 'episode_index', 'episode_seed']) {
    if (!Number.isInteger(metadata[key])) throw new TypeError(`metadata.${key} must be an integer`);
  }
  if (!(metadata.dt > 0) || !Number.isFinite(metadata.dt)) throw new TypeError('metadata.dt must be positive and finite');
  if (!Array.isArray(metadata.horizon_seconds) || metadata.horizon_seconds.length !== HORIZONS.length ||
      metadata.horizon_seconds.some((value, index) => value !== HORIZONS[index])) {
    throw new TypeError('metadata.horizon_seconds must be [0.5, 1, 2]');
  }
  if (typeof metadata.scenario !== 'string' || !metadata.scenario) {
    throw new TypeError('metadata scenario is required');
  }
  if (!(metadata.sensor_range > 0) || !Number.isFinite(metadata.sensor_range)) {
    throw new TypeError('metadata.sensor_range must be positive and finite');
  }
  for (const sourceName of ['trajectories', 'checkpoint', 'predictions']) {
    const source = metadata.sources?.[sourceName];
    if (!source || typeof source.path !== 'string' || !source.path ||
        typeof source.sha256 !== 'string' || !/^[0-9a-f]{64}$/i.test(source.sha256)) {
      throw new TypeError(`metadata.sources.${sourceName} must contain a path and SHA-256`);
    }
  }
  if (!blocker) throw new TypeError('blocker is required');
  ['x', 'z', 'halfX', 'halfZ'].forEach(key => finiteNumber(blocker[key], `blocker.${key}`));
  if (blocker.halfX <= 0 || blocker.halfZ <= 0) throw new TypeError('blocker half sizes must be positive');
  if (!Array.isArray(frames) || frames.length === 0) throw new TypeError('frames must be nonempty');
  if (metadata.focus_tick < 0 || metadata.focus_tick >= frames.length) throw new TypeError('metadata.focus_tick is outside frames');

  frames.forEach((frame, tick) => {
    if (!frame || frame.tick !== tick) throw new TypeError(`frames[${tick}].tick must equal its index`);
    for (const egoName of ['a', 'b']) {
      const ego = frame[egoName];
      if (!ego) throw new TypeError(`frames[${tick}].${egoName} is required`);
      ['x', 'z', 'vx', 'vz'].forEach(key => finiteNumber(ego[key], `frames[${tick}].${egoName}.${key}`));
    }
    if (!Array.isArray(frame.objects) || frame.objects.length !== 3) throw new TypeError(`frames[${tick}].objects must have length 3`);
    frame.objects.forEach((object, index) => {
      ['x', 'z', 'vx', 'vz'].forEach(key => finiteNumber(object[key], `frames[${tick}].objects[${index}].${key}`));
      if (typeof object.visibleA !== 'boolean' || typeof object.visibleB !== 'boolean') {
        throw new TypeError(`frames[${tick}].objects[${index}] visibility must be boolean`);
      }
    });
    vector(frame.observationA, 16, `frames[${tick}].observationA`);
    vector(frame.observationB, 16, `frames[${tick}].observationB`);
    vector(frame.embeddingA, 24, `frames[${tick}].embeddingA`);
    vector(frame.embeddingB, 24, `frames[${tick}].embeddingB`);
    matrix(frame.statesBefore, 3, 16, `frames[${tick}].statesBefore`);
    matrix(frame.statesAfter, 3, 16, `frames[${tick}].statesAfter`);
    matrix(frame.statesB, 3, 16, `frames[${tick}].statesB`);
    for (const key of ['predictionsBefore', 'predictionsAfter', 'truthFuture', 'baselinePredictions']) {
      forecasts(frame[key], HORIZONS.length, `frames[${tick}].${key}`);
    }
    const message = frame.message;
    if (!message || !Number.isInteger(message.object_id) || message.object_id < 0 || message.object_id > 2) {
      throw new TypeError(`frames[${tick}].message.object_id must be 0..2`);
    }
    vector(message.values, 8, `frames[${tick}].message.values`);
    vector(message.context_values, 16, `frames[${tick}].message.context_values`);
    if (message.forward_bytes !== 39 || message.context_bytes !== 71 || message.total_bytes !== 110) {
      throw new TypeError(`frames[${tick}].message byte counts must be 39/71/110`);
    }
  });
  return recording;
}

function meanDistance(prediction, truth) {
  return prediction.reduce((sum, point, index) =>
    sum + Math.hypot(point[0] - truth[index][0], point[1] - truth[index][1]), 0) / prediction.length;
}

function tickAt(time, focusTick, lastTick) {
  if (time < 8) return Math.round(time / 8 * focusTick);
  if (time < 49) return focusTick;
  return Math.round(focusTick + (time - 49) / 15 * (lastTick - focusTick));
}

export function recordedAt(recording, seconds, communication = true) {
  // The load boundary validates once; animation calls only select a recorded frame.
  const base = storyAt(seconds, communication);
  const time = clamp(base.time, 0, DURATION);
  const tick = tickAt(time, recording.metadata.focus_tick, recording.frames.length - 1);
  const recordedFrame = recording.frames[tick];
  const focusObjectId = recording.metadata.focus_object_id;
  const pedestrian = recordedFrame.objects[focusObjectId];
  const received = Boolean(communication && time >= 47);
  const truthFuture = recordedFrame.truthFuture;
  const predictionsBefore = recordedFrame.predictionsBefore;
  const predictionsAfter = recordedFrame.predictionsAfter;
  const activePredictions = received ? predictionsAfter : predictionsBefore;
  const focusTruth = truthFuture[focusObjectId];
  const futurePoint = activePredictions[focusObjectId].at(-1);

  return {
    ...base,
    recorded: true,
    recording,
    recordedFrame,
    tick,
    simulationTime: tick * recording.metadata.dt,
    blocker: recording.blocker,
    objects: recordedFrame.objects,
    focusObjectId,
    selectedObjectId: recordedFrame.message.object_id,
    ego: { a: recordedFrame.a, b: recordedFrame.b },
    a: recordedFrame.a,
    b: recordedFrame.b,
    pedestrian,
    future: { x: futurePoint[0], z: futurePoint[1] },
    visibleA: pedestrian.visibleA,
    visibleB: pedestrian.visibleB,
    needsTrack: true,
    packet: recordedFrame.message.values,
    received,
    communication: Boolean(communication),
    observationA: recordedFrame.observationA,
    observationB: recordedFrame.observationB,
    rawEmbeddingA: recordedFrame.embeddingA,
    rawEmbeddingB: recordedFrame.embeddingB,
    embeddingALocal: recordedFrame.statesBefore[focusObjectId],
    embeddingA: received ? recordedFrame.statesAfter[focusObjectId] : recordedFrame.statesBefore[focusObjectId],
    embeddingB: recordedFrame.statesB[focusObjectId],
    truthFuture,
    predictionsBefore,
    predictionsAfter,
    baselinePredictions: recordedFrame.baselinePredictions,
    activePredictions,
    horizonSeconds: recording.metadata.horizon_seconds,
    beforeADE: meanDistance(predictionsBefore[focusObjectId], focusTruth),
    afterADE: meanDistance(predictionsAfter[focusObjectId], focusTruth),
    prediction: { crossingKnown: false, stopX: recordedFrame.a.x },
  };
}
