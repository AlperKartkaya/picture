import { BLOCKER, CHAPTERS, occluded } from './story-state.mjs';

// Real separation, not a polygon-offset workaround for coplanar lawn/path tops.
export const VILLA_SURFACES = { lawnY: .07, lawnHeight: .14, pathY: .17, pathHeight: .04 };

// Bulbs face local +z; both focal lanes must see the front of their signal.
export const TRAFFIC_SIGNAL_YAW = { a: -Math.PI / 2, b: Math.PI };

export function sharedPedestrianEstimate(frame, agent) {
  if (agent !== 'a' || !frame.received || frame.visibleA || frame.illustratedEnding) return null;
  if (frame.recorded) {
    // A forecast is observable model output; do not reveal hidden scene truth.
    const [x, z] = frame.predictionsAfter[frame.focusObjectId][0];
    return { x, z, label: `B → A · forecast +${frame.horizonSeconds[0]} s` };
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

export function applyInspectionFog(material, uniforms) {
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = `varying vec3 vInspectionWorld;\n${shader.vertexShader}`
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvInspectionWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    shader.fragmentShader = `
      varying vec3 vInspectionWorld;
      uniform float inspectionEnabled;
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
          if (inspectionOccluded(point)) haze = 1.0;
          gl_FragColor.rgb = mix(gl_FragColor.rgb, inspectionColor, haze * 0.98);
        }`);
  };
  material.customProgramCacheKey = () => 'local-visibility-fog-v1';
}
