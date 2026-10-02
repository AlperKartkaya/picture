import { BLOCKER, CHAPTERS, DURATION, RECORDED_END, storyAt, clamp, stoppingPose, occluded } from './story-state.mjs';

// Real separation, not a polygon-offset workaround for coplanar lawn/path tops.
export const VILLA_SURFACES = { lawnY: .07, lawnHeight: .14, pathY: .17, pathHeight: .04 };

// Bulbs face local +z; both focal lanes must see the front of their signal.
export const TRAFFIC_SIGNAL_YAW = { a: -Math.PI / 2, b: Math.PI };

export const WEST_STOP_LINE = -7;

export function inspectionAgent(frame, state) {
  if (state.inspection) return state.inspection;
  if (state.explore) return null;
  if ((frame.chapter === 1 || frame.chapter === 2) && frame.time < CHAPTERS[frame.chapter + 1].start - .4) {
    return frame.chapter === 1 ? 'a' : 'b';
  }
  return frame.chapter === 5 && frame.time < DURATION - .8 ? 'a' : null;
}

export function trafficPresentation(frame) {
  // Scripted scene motion is separate from the unchanged experiment snapshot.
  const duration = DURATION - .8 - CHAPTERS[5].start;
  const elapsed = clamp(frame.time - CHAPTERS[5].start, 0, duration);
  const stopX = WEST_STOP_LINE - 2.3; // bumper and stop-line paint clearance
  const focusA = frame.recorded ? frame.recording.frames[frame.recording.metadata.focus_tick].a
    : { x: -12.5, z: 2.1, vx: .25, vz: 0 };
  const startA = { ...focusA, vx: 2 * (stopX - focusA.x) / duration };
  const a = frame.time < CHAPTERS[5].start
    ? frame.recorded ? frame.a : { ...focusA, x: -13 + .25 * Math.min(frame.time, CHAPTERS[1].start) }
    : stoppingPose(startA, { x: stopX, z: startA.z }, elapsed, duration);
  const sourceBlocker = frame.blocker || BLOCKER;
  const vanStopX = WEST_STOP_LINE - sourceBlocker.halfX - .1;
  const vanFocusX = vanStopX - 1;
  const vanStart = { x: vanFocusX, z: sourceBlocker.z, vx: 2 / duration, vz: 0 };
  const van = frame.time < CHAPTERS[1].start
    ? { ...vanStart, x: vanFocusX - 1.5 * (1 - frame.time / CHAPTERS[1].start) ** 2,
      vx: 3 / CHAPTERS[1].start * (1 - frame.time / CHAPTERS[1].start) }
    : stoppingPose(vanStart, { x: vanStopX, z: vanStart.z }, elapsed, duration);
  const blocker = { ...sourceBlocker, x: van.x, z: van.z };
  let pedestrian = frame.pedestrian;
  const illustratedEnding = frame.time > RECORDED_END;
  if (illustratedEnding) {
    const startPedestrian = frame.recorded ? frame.recording.frames.at(-1).objects[frame.focusObjectId]
      : storyAt(RECORDED_END).pedestrian;
    const rate = frame.recorded ? (frame.recording.frames.length - 1 - frame.recording.metadata.focus_tick)
      * frame.recording.metadata.dt / (RECORDED_END - CHAPTERS[5].start) : 1;
    pedestrian = stoppingPose(startPedestrian, { x: -5.3, z: a.z + .6 }, frame.time - RECORDED_END, DURATION - RECORDED_END, rate);
  }
  const world = { a, b: frame.b, blocker };
  const range = frame.recorded ? frame.recording.metadata.sensor_range : 18;
  return { ...frame, a, pedestrian,
    objects: frame.objects?.map((object, index) => index === frame.focusObjectId ? pedestrian : object), ego: { a, b: frame.b }, blocker, sceneTraffic: true, illustratedEnding,
    brakingA: frame.time >= CHAPTERS[5].start, brakingVan: frame.time < CHAPTERS[1].start || frame.time >= CHAPTERS[5].start,
    visibleA: locallyVisible(world, 'a', pedestrian, range),
    visibleB: locallyVisible(world, 'b', pedestrian, range) };
}

export function sharedPedestrianEstimate(frame, agent) {
  if (agent !== 'a' || !frame.received || frame.visibleA || frame.illustratedEnding) return null;
  if (frame.recorded) {
    // A forecast is observable model output; do not reveal hidden scene truth.
    const [x, z] = frame.predictionsAfter[frame.focusObjectId][0];
    return { x, z, label: `B → A · pedestrian forecast +${frame.horizonSeconds[0]} s` };
  }
  const [x, z, vx, vz] = frame.packet;
  const elapsed = Math.max(0, frame.time - CHAPTERS[5].start);
  return { x: x + vx * elapsed, z: z + vz * elapsed, label: 'B → A · shared pedestrian track' };
}

export function inspectionTransition(state, agent) {
  if (state.inspection && (agent === null || agent === state.inspection)) {
    return { ...state, ...state.inspectionRestore, inspection: null, inspectionRestore: null };
  }
  return { ...state, inspection: agent, playing: false, explore: false,
    inspectionRestore: state.inspectionRestore || { time: state.time, playing: state.playing, explore: state.explore } };
}

export function locallyVisible(frame, agent, point, range = 18) {
  const ego = frame[agent];
  return Math.hypot(point.x - ego.x, point.z - ego.z) <= range && !occluded(ego, point, frame.blocker || BLOCKER);
}

export function isDecelerating(previous, current) {
  return Boolean(previous && Math.hypot(previous.vx, previous.vz) - Math.hypot(current.vx, current.vz) > .025);
}

export function applyInspectionFog(material, uniforms, occluder = false) {
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms);
    shader.uniforms.inspectionOccluder = { value: Number(occluder) };
    shader.vertexShader = `varying vec3 vInspectionWorld;\n${shader.vertexShader}`
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvInspectionWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    shader.fragmentShader = `
      varying vec3 vInspectionWorld;
      uniform float inspectionEnabled;
      uniform float inspectionOccluder;
      uniform vec2 inspectionEgo;
      uniform vec4 inspectionBounds;
      uniform float inspectionRange;
      uniform vec3 inspectionColor;
      bool inspectionOccluded(vec2 point) {
        vec2 delta = point - inspectionEgo;
        float enter = 0.0, leave = 1.0;
        for (int axis = 0; axis < 2; axis++) {
          float origin = inspectionEgo[axis];
          float low = inspectionBounds[axis], high = inspectionBounds[axis + 2];
          if (abs(delta[axis]) < 0.00001) {
            if (origin < low || origin > high) return false;
          } else {
            float a = (low - origin) / delta[axis], b = (high - origin) / delta[axis];
            enter = max(enter, min(a, b)); leave = min(leave, max(a, b));
            if (enter > leave) return false;
          }
        }
        return leave > 0.0 && enter < 1.0;
      }
      ${shader.fragmentShader}`.replace('#include <fog_fragment>', `#include <fog_fragment>
        if (inspectionEnabled > 0.5) {
          vec2 point = vInspectionWorld.xz;
          float haze = smoothstep(inspectionRange - 0.4, inspectionRange, distance(point, inspectionEgo));
          if (inspectionOccluder < 0.5 && inspectionOccluded(point)) haze = 1.0;
          gl_FragColor.rgb = mix(gl_FragColor.rgb, inspectionColor, haze * 0.98);
        }`);
  };
  material.customProgramCacheKey = () => 'local-visibility-fog-v2';
}
