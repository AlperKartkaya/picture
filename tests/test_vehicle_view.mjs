import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import * as THREE from '../demo/vendor/three/three.module.js';
import { VILLA_SURFACES, TRAFFIC_SIGNAL_YAW, WEST_STOP_LINE, trafficPresentation, inspectionAgent, sharedPedestrianEstimate, inspectionTransition, locallyVisible, isDecelerating, applyInspectionFog } from '../demo/vehicle-view.mjs';
import { storyAt } from '../demo/story-state.mjs';

test('inspection freezes and restores the exact story and prior playback mode', () => {
  for (const playing of [true, false]) for (const explore of [true, false]) {
    const original = { time: 6.2, playing, explore, inspection: null };
    const inspected = inspectionTransition(original, 'a');
    assert.equal(inspected.playing, false);
    assert.equal(inspected.explore, false);
    assert.equal(inspected.time, original.time);
    const switched = inspectionTransition(inspected, 'b');
    const restored = inspectionTransition(switched, 'b');
    assert.equal(restored.time, original.time);
    assert.equal(restored.playing, playing);
    assert.equal(restored.explore, explore);
    assert.equal(restored.inspection, null);
    assert.deepEqual(inspectionTransition(inspected, null), inspectionTransition(inspected, 'a'));
  }
});

test('local visibility respects actual range and blocker, never received messages', () => {
  const frame = storyAt(2);
  assert.equal(locallyVisible(frame, 'a', frame.pedestrian, 18), false);
  assert.equal(locallyVisible(frame, 'b', frame.pedestrian, 18), true);
  assert.equal(locallyVisible(frame, 'a', { x: 100, z: 100 }, 18), false);
  assert.equal(locallyVisible({ ...frame, received: true }, 'a', frame.pedestrian, 18), false);
  assert.equal(locallyVisible({ ...frame, blocker: { x: -5, z: -20, halfX: 2, halfZ: 1 } }, 'a', frame.pedestrian, 18), true);
});

test('villa path has a real depth gap above the lawn', () => {
  assert.ok(VILLA_SURFACES.pathY - VILLA_SURFACES.pathHeight / 2 > VILLA_SURFACES.lawnY + VILLA_SURFACES.lawnHeight / 2);
});

test('recorded braking requires measured speed reduction, not a received message', () => {
  assert.equal(isDecelerating({ vx: 2, vz: 0 }, { vx: 1.5, vz: 0 }), true);
  assert.equal(isDecelerating({ vx: 2, vz: 0 }, { vx: 2, vz: 0 }), false);
  assert.equal(isDecelerating(null, { vx: 1, vz: 0 }), false);
});

test('fog patch preserves the PBR pipeline and has one stable shader cache key', () => {
  const material = new THREE.MeshStandardMaterial();
  const uniforms = { inspectionEnabled: { value: 0 }, inspectionEgo: { value: new THREE.Vector2() }, inspectionBounds: { value: new THREE.Vector4() }, inspectionRange: { value: 18 }, inspectionColor: { value: new THREE.Color(0x101820) } };
  applyInspectionFog(material, uniforms);
  for (const type of ['standard', 'physical', 'basic', 'dashed']) {
  const shader = { uniforms: {}, vertexShader: THREE.ShaderLib[type].vertexShader, fragmentShader: THREE.ShaderLib[type].fragmentShader };
  material.onBeforeCompile(shader);
  assert.equal(shader.uniforms.inspectionEnabled, uniforms.inspectionEnabled);
  assert.ok(shader.vertexShader.includes('vInspectionWorld'));
  assert.ok(shader.fragmentShader.includes('inspectionOccluded'));
  assert.ok(shader.fragmentShader.includes('#include <fog_fragment>'));
  assert.equal(shader.uniforms.inspectionOccluder.value, 0);
  assert.ok(shader.fragmentShader.includes('inspectionOccluder < 0.5 && inspectionOccluded(point)'));
  assert.equal(material.customProgramCacheKey(), 'local-visibility-fog-v2');
  }
  const vanMaterial = material.clone();
  applyInspectionFog(vanMaterial, uniforms, true);
  const shader = { uniforms: {}, vertexShader: THREE.ShaderLib.physical.vertexShader, fragmentShader: THREE.ShaderLib.physical.fragmentShader };
  vanMaterial.onBeforeCompile(shader);
  assert.equal(shader.uniforms.inspectionOccluder.value, 1);
  assert.ok(shader.fragmentShader.includes('distance(point, inspectionEgo)')); // Range still applies.
  assert.equal(vanMaterial.customProgramCacheKey(), material.customProgramCacheKey());
});


test('inspection visibility agrees with all recorded object visibility flags', () => {
  const recording = JSON.parse(fs.readFileSync(new URL('../demo/data/vehicle-evidence.json', import.meta.url), 'utf8'));
  for (const recordedFrame of recording.frames) {
    const frame = { ...recordedFrame, blocker: recording.blocker };
    for (const point of frame.objects) for (const agent of ['a', 'b']) {
      assert.equal(locallyVisible(frame, agent, point, recording.metadata.sensor_range), point[agent === 'a' ? 'visibleA' : 'visibleB']);
    }
  }
});


test('A can inspect shared pedestrian knowledge despite direct occlusion', () => {
  const before = storyAt(10.79);
  const after = storyAt(10.8);
  assert.equal(sharedPedestrianEstimate(before, 'a'), null);
  assert.equal(locallyVisible(after, 'a', after.pedestrian), false);
  const shared = sharedPedestrianEstimate(after, 'a');
  assert(shared);
  assert.deepEqual({ x: shared.x, z: shared.z }, { x: after.packet[0], z: after.packet[1] });
  assert.equal(sharedPedestrianEstimate(storyAt(10.8, false), 'a'), null);
  assert.equal(sharedPedestrianEstimate(after, 'b'), null);
  assert.equal(sharedPedestrianEstimate(after, null), null);
  assert.equal(sharedPedestrianEstimate({ ...after, visibleA: true }, 'a'), null);
  assert.equal(sharedPedestrianEstimate({ ...after, illustratedEnding: true }, 'a'), null);
});

test('recorded shared marker comes from fused forecast, never hidden truth', () => {
  const recording = JSON.parse(fs.readFileSync(new URL('../demo/data/vehicle-evidence.json', import.meta.url), 'utf8'));
  const source = recording.frames[recording.metadata.focus_tick];
  const frame = { recorded: true, received: true, visibleA: false,
    focusObjectId: 0, predictionsAfter: source.predictionsAfter, horizonSeconds: [.5, 1, 2] };
  const shared = sharedPedestrianEstimate(frame, 'a');
  assert.deepEqual([shared.x, shared.z], source.predictionsAfter[0][0]);
  assert(shared.label.includes('0.5'));
  assert.deepEqual(sharedPedestrianEstimate({ ...frame, pedestrian: { x: 999, z: 999 } }, 'a'), shared);
});

test('traffic signal bulb faces oppose the approaching vehicle directions', () => {
  for (const [agent, direction] of [['a', new THREE.Vector3(1, 0, 0)], ['b', new THREE.Vector3(0, 0, 1)]]) {
    const normal = new THREE.Vector3(0, 0, 1).applyAxisAngle(new THREE.Vector3(0, 1, 0), TRAFFIC_SIGNAL_YAW[agent]);
    assert(normal.dot(direction) < -.999);
  }
});


test('automatic close-ups use local views without pausing or replacing manual inspection', () => {
  const state = { playing: true, inspection: null, explore: false };
  for (const [time, expected] of [[0, null], [2, 'a'], [4.2, null], [4.5, 'b'], [6.9, null], [9, null], [11.5, 'a'], [16, 'a'], [17.5, null]]) {
    assert.equal(inspectionAgent(storyAt(time), state), expected);
    assert.equal(state.playing, true);
  }
  assert.equal(inspectionAgent(storyAt(2), { ...state, explore: true }), null);
  assert.equal(inspectionAgent(storyAt(2), { ...state, inspection: 'b' }), 'b');
});

test('display traffic moves smoothly and stops before the stop line and crosswalk', async () => {
  const { recordedAt, validateRecording } = await import('../demo/vehicle-recording.mjs');
  const recording = validateRecording(JSON.parse(fs.readFileSync(new URL('../demo/data/vehicle-evidence.json', import.meta.url), 'utf8')));
  const original = JSON.stringify(recording);
  for (const mode of ['concept', 'recorded']) {
    const source = t => mode === 'recorded' ? recordedAt(recording, t) : storyAt(t);
    const display = t => trafficPresentation(source(t));
    assert.equal(display(2).visibleA, false);
    assert.equal(display(4.5).visibleB, true);
    assert(sharedPedestrianEstimate(display(11.5), inspectionAgent(display(11.5), { inspection: null, explore: false })));
    assert(display(0).blocker.x < display(2).blocker.x);
    assert(display(11.5).blocker.x < display(17.2).blocker.x);
    assert(display(12).a.vx > display(16).a.vx);
    for (let t = 0; t <= 18; t += .1) {
      const frame = display(t);
      assert(frame.a.x + 2.22 < WEST_STOP_LINE);
      assert(frame.blocker.x + frame.blocker.halfX < WEST_STOP_LINE);
      assert(frame.a.x + 2.22 < -6.125);
      const next = display(t + .001);
      assert(Math.abs(next.a.x - frame.a.x) < .006);
      assert(Math.abs(next.blocker.x - frame.blocker.x) < .006);
    }
    const final = display(18);
    assert.equal(final.a.vx, 0);
    assert.equal(final.brakingA, true);
    assert.equal(final.brakingVan, true);
    assert.equal(final.pedestrian.x, -5.3);
    const gap = final.pedestrian.x - (final.a.x + 2.22);
    assert(gap > .5 && gap < 2);
    assert(final.pedestrian.z > final.a.z);
    assert.equal(final.visibleA, locallyVisible(final, 'a', final.pedestrian));
    const after = display(12);
    const without = trafficPresentation(mode === 'recorded' ? recordedAt(recording, 12, false) : storyAt(12, false));
    assert.deepEqual(after.a, without.a);
    assert.deepEqual(after.blocker, without.blocker);
    if (mode === 'recorded') {
      assert.equal(after.recordedFrame, source(12).recordedFrame);
      assert.equal(after.observationA, source(12).observationA);
      assert.equal(after.predictionsAfter, source(12).predictionsAfter);
      assert.equal(after.afterADE, source(12).afterADE);
      assert.equal(display(14).observationA[4], 0); // Preserve the original later red light.
    }
  }
  assert.equal(JSON.stringify(recording), original);
});

test('the physical pedestrian emerges continuously, separate from its forecast marker', async () => {
  const { recordedAt } = await import('../demo/vehicle-recording.mjs');
  const recording = JSON.parse(fs.readFileSync(new URL('../demo/data/vehicle-evidence.json', import.meta.url), 'utf8'));
  for (const recorded of [false, true]) {
    const display = t => trafficPresentation(recorded ? recordedAt(recording, t) : storyAt(t));
    let emergence = false;
    for (let t = 11.5; t < 18; t += .001) {
      const from = display(t), to = display(t + .001);
      assert(Math.hypot(to.pedestrian.x - from.pedestrian.x, to.pedestrian.z - from.pedestrian.z) < .004);
      if (!from.visibleA && to.visibleA) emergence = true;
    }
    assert(emergence);
  }
  const script = fs.readFileSync(new URL('../demo/story.js', import.meta.url), 'utf8');
  assert(!script.includes('sharedPedestrian = person('));
  assert(script.includes("positionLabel('label-shared', remoteRing.position"));
  const masking = script.slice(script.indexOf('const actors ='), script.indexOf("$('label-pedestrian').hidden =", script.indexOf('const actors =')));
  assert(!masking.includes('[pedestrian, frame.pedestrian]')); // Its fragments, not its center, control emergence.
  assert(script.includes('applyInspectionFog(part.material, inspectionUniforms, true)'));
});
