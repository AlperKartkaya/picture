import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/RoomEnvironment.js';
import { BLOCKER, CHAPTERS, DURATION, clamp, formatTime, narrativeFor, storyAt } from './story-state.mjs';
import { recordedAt, validateRecording } from './vehicle-recording.mjs';

const $ = id => document.getElementById(id);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
let recording = null;
try {
  const response = await fetch('./data/vehicle-evidence.json');
  if (!response.ok) throw new Error(`Recorded artifact: HTTP ${response.status}`);
  recording = validateRecording(await response.json());
} catch (error) {
  $('recorded').disabled = true;
  $('recorded').setAttribute('aria-pressed', 'false');
  $('recorded').title = `Recorded artifact unavailable: ${error.message}`;
}
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(devicePixelRatio, innerWidth < 720 ? 1.25 : 1.75));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.setClearColor(0x101820);
$('world').append(renderer.domElement);
const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x101820, 48, 105);
// Static studio reflections, not a live reflection or perception model.
const room = new RoomEnvironment();
const pmrem = new THREE.PMREMGenerator(renderer);
const environmentTarget = pmrem.fromScene(room);
scene.environment = environmentTarget.texture;
scene.environmentIntensity = .45;
room.dispose(); pmrem.dispose();
const camera = new THREE.PerspectiveCamera(38, 1, .1, 160);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = !reducedMotion;
controls.enablePan = false;
controls.minDistance = 10;
controls.maxDistance = 75;
controls.maxPolarAngle = Math.PI / 2.3;
controls.enabled = false;
const ambient = new THREE.HemisphereLight(0x98b5d1, 0x202820, 1.4);
scene.add(ambient);
const sun = new THREE.DirectionalLight(0xffdcc0, 2.4);
sun.position.set(-18, 35, 22);
sun.castShadow = true;
sun.shadow.mapSize.set(innerWidth < 720 ? 1024 : 2048, innerWidth < 720 ? 1024 : 2048);
Object.assign(sun.shadow.camera, { left: -37, right: 37, top: 37, bottom: -37, near: 1, far: 95 });
sun.shadow.bias = -.0004;
sun.shadow.normalBias = .035;
scene.add(sun);
const rimLight = new THREE.DirectionalLight(0x92bde0, 1.1);
rimLight.position.set(15, 14, -22); scene.add(rimLight);
const materials = new Map();
function material(color, options = {}) {
  const key = `${color}:${JSON.stringify(options)}`;
  if (!materials.has(key)) {
    const { physical, ...properties } = options;
    const Material = physical ? THREE.MeshPhysicalMaterial : THREE.MeshStandardMaterial;
    materials.set(key, new Material({ color, roughness: .8, ...properties }));
  }
  return materials.get(key);
}
const boxGeometry = new THREE.BoxGeometry(1, 1, 1);
const sphereGeometry = new THREE.SphereGeometry(1, 20, 14);
const cylinderGeometry = new THREE.CylinderGeometry(1, 1, 1, 24);
function mesh(geometry, color, parent = scene, options = {}) {
  const item = new THREE.Mesh(geometry, material(color, options));
  item.castShadow = !options.transparent;
  item.receiveShadow = true;
  parent.add(item);
  return item;
}
function box(x, y, z, w, h, d, color, parent = scene, options = {}) {
  const item = mesh(boxGeometry, color, parent, options);
  item.position.set(x, y, z);
  item.scale.set(w, h, d);
  return item;
}
function ball(x, y, z, w, h, d, color, parent = scene) {
  const item = mesh(sphereGeometry, color, parent);
  item.position.set(x, y, z);
  item.scale.set(w, h, d);
  return item;
}
function cylinder(x, y, z, radius, height, color, parent = scene) {
  const item = mesh(cylinderGeometry, color, parent);
  item.position.set(x, y, z);
  item.scale.set(radius, height, radius);
  return item;
}
function line(points, color, dashed = false, parent = scene) {
  const geo = new THREE.BufferGeometry().setFromPoints(points.map(p => new THREE.Vector3(...p)));
  const mat = dashed ? new THREE.LineDashedMaterial({ color, dashSize: .38, gapSize: .25 }) : new THREE.LineBasicMaterial({ color });
  const item = new THREE.Line(geo, mat);
  if (dashed) item.computeLineDistances();
  parent.add(item);
  return item;
}
function tree(x, z, size = 1) {
  const group = new THREE.Group();
  group.position.set(x, 0, z);
  scene.add(group);
  cylinder(0, 1.1, 0, .15, 2.2, 0x554a3b, group);
  ball(0, 2.9, 0, 1.05, 1.25, .95, 0x354f3b, group);
  ball(.55, 2.7, .2, .65, .85, .65, 0x486446, group);
  ball(-.45, 2.6, -.2, .7, .85, .7, 0x2d4537, group);
  group.scale.setScalar(size);
}
function villa(x, z, color, rotate = 0) {
  const group = new THREE.Group();
  group.position.set(x, 0, z);
  group.rotation.y = rotate;
  scene.add(group);
  box(0, .07, 0, 9, .14, 10, 0x39443a, group);
  box(0, 1.6, -.5, 5.5, 3.1, 4.5, color, group);
  const roofShape = new THREE.Shape();
  roofShape.moveTo(-3.1, 0); roofShape.lineTo(0, 1.5); roofShape.lineTo(3.1, 0); roofShape.closePath();
  const roof = mesh(new THREE.ExtrudeGeometry(roofShape, { depth: 5.1, bevelEnabled: false }), 0x65473c, group);
  roof.position.set(0, 3.1, -3.05);
  for (let tile = -2.8; tile < 3; tile += .32) {
    line([[tile, 3.12 + (3.1 - Math.abs(tile)) / 3.1 * 1.5, -3.05], [tile, 3.12 + (3.1 - Math.abs(tile)) / 3.1 * 1.5, 2.05]], 0x44382f, false, group);
  }
  box(1.7, 4.15, -1.6, .5, 1.8, .6, 0xa29784, group);
  for (const side of [-1.7, 1.7]) {
    box(side, 1.85, 1.765, 1.05, 1.1, .06, 0x78715b, group, { emissive: 0xf0c886, emissiveIntensity: .42, roughness: .25 });
    box(side, 1.85, 1.81, 1.05, .04, .07, 0xb9b8aa, group);
    box(side - .67, 1.85, 1.8, .23, 1.2, .12, 0x60685d, group);
    box(side + .67, 1.85, 1.8, .23, 1.2, .12, 0x60685d, group);
    box(side, 1.85, 1.81, .04, 1.1, .05, 0xb9b8aa, group);
  }
  box(0, .9, 1.8, .8, 1.8, .08, 0x4a514b, group);
  box(0, .08, 3.2, 1.35, .12, 2.6, 0x858c87, group);
  for (const side of [-4.3, 4.3]) {
    box(side, .35, 0, .28, .7, 9.5, 0x304731, group);
  }
  box(0, .35, -4.7, 8.9, .7, .28, 0x304731, group);
  box(-2.8, .16, 3.2, 2, .18, 2, 0x6a7775, group);
  box(-2.8, .26, 3.2, 1.6, .03, 1.6, 0x264b59, group);
  tree(x + 3.2, z + 3.1, .85);
  tree(x - 3.3, z - 3.2, .7);
}

// Original procedural neighborhood; shared geometry, no remote models or texture assets.
box(0, -.5, 0, 58, .9, 53, 0x344235);
box(0, -.04, 0, 57, .12, 9.4, 0x8a918d);
box(0, -.03, 0, 9.4, .14, 52, 0x8a918d);
box(0, .02, 0, 57, .08, 7, 0x30373e);
box(0, .025, 0, 7, .09, 52, 0x30373e);
for (let i = -25; i <= 25; i += 4) {
  if (Math.abs(i) > 5) {
    box(i, .08, 0, 1.7, .018, .09, 0xb3b5aa);
    box(0, .09, i, .09, .018, 1.7, 0xb3b5aa);
  }
}
for (const side of [-1, 1]) {
  for (let stripe = -2.8; stripe < 3; stripe += .8) {
    box(side * 5.3, .09, stripe, 1.65, .02, .35, 0xc6c8bd);
    box(stripe, .095, side * 5.3, .35, .02, 1.65, 0xc6c8bd);
  }
  box(side * 7, .09, 1.8, .12, .02, 3.1, 0xc6c8bd);
  box(1.8, .095, side * 7, 3.1, .02, .12, 0xc6c8bd);
}
for (const [x, z, rotation] of [[-17, -13, 0], [-17, 13, Math.PI], [15, -13, 0], [15, 13, Math.PI], [-28, -13, 0], [27, 13, Math.PI]]) {
  villa(x, z, (x > 0 ? 0xaba394 : 0xbeb7a9), rotation);
}
for (const [x, z] of [[-24, 6], [-10, 6], [10, 6], [23, 6], [-24, -6], [10, -6], [23, -6], [-6, 21], [6, -21]]) tree(x, z, .8);
function signal(x, z, yaw) {
  const group = new THREE.Group(); group.position.set(x, 0, z); group.rotation.y = yaw; scene.add(group);
  cylinder(0, 1.8, 0, .075, 3.6, 0x4d595e, group);
  box(0, 3.05, .15, .45, 1.1, .35, 0x20272a, group);
  const bulbs = [];
  for (let i = 0; i < 3; i++) {
    const color = i === 2 ? 0x6cd7a1 : 0x293236;
    const bulb = ball(0, 3.38 - i * .32, .35, .105, .105, .035, color, group);
    bulb.material = material(color, { emissive: color, emissiveIntensity: i === 2 ? 1.5 : 0 });
    bulbs.push(bulb);
  }
  return bulbs;
}
const signals = [signal(-4.4, 4.4, Math.PI / 2), signal(4.4, -4.4, 0)];
for (const [x, z] of [[-13, 4.2], [13, -4.2], [4.2, 18], [-4.2, -18]]) {
  cylinder(x, 2.2, z, .045, 4.4, 0x4d595e);
  box(x + .3, 4.35, z, .75, .12, .25, 0x9eaaa8);
  box(x + .3, 4.28, z, .56, .025, .18, 0xffddb1, scene, { emissive: 0xffddb1, emissiveIntensity: 2 });
  const lamp = new THREE.PointLight(0xffd6a0, 8, 7, 2);
  lamp.position.set(x + .3, 4.1, z); scene.add(lamp);
}
// Beveled silhouettes are shared by all cars; detailed paint and glass use Three's PBR materials.
const bodyOutline = new THREE.Shape();
bodyOutline.moveTo(-1.95, -.86);
bodyOutline.quadraticCurveTo(-2.15, -.86, -2.15, -.62);
bodyOutline.lineTo(-2.15, .62);
bodyOutline.quadraticCurveTo(-2.15, .86, -1.95, .86);
bodyOutline.lineTo(1.88, .86);
bodyOutline.quadraticCurveTo(2.15, .86, 2.15, .55);
bodyOutline.lineTo(2.15, -.55);
bodyOutline.quadraticCurveTo(2.15, -.86, 1.88, -.86);
bodyOutline.closePath();
const bodyGeometry = new THREE.ExtrudeGeometry(bodyOutline, { depth: .43, bevelEnabled: true, bevelSize: .06, bevelThickness: .07, bevelSegments: 3, steps: 1, curveSegments: 10 });
bodyGeometry.rotateX(-Math.PI / 2);
const cabinOutline = new THREE.Shape();
cabinOutline.moveTo(-1.45, 0); cabinOutline.lineTo(-.95, .64);
cabinOutline.quadraticCurveTo(-.83, .72, -.62, .72);
cabinOutline.lineTo(.48, .72); cabinOutline.lineTo(1.13, 0); cabinOutline.closePath();
const cabinGeometry = new THREE.ExtrudeGeometry(cabinOutline, { depth: 1.45, bevelEnabled: true, bevelSize: .035, bevelThickness: .025, bevelSegments: 2, steps: 1 });
cabinGeometry.translate(0, 0, -.725);
const tireGeometry = new THREE.TorusGeometry(.29, .1, 10, 28);
function car(color, van = false) {
  const group = new THREE.Group(); scene.add(group);
  const paint = { physical: true, metalness: .58, roughness: .27, clearcoat: .85, clearcoatRoughness: .2 };
  const glass = { physical: true, metalness: .2, roughness: .12, clearcoat: 1 };
  const body = mesh(bodyGeometry, color, group, paint); body.position.y = .48;
  box(0, .38, 0, 3.95, .2, 1.65, 0x1a2025, group);
  if (van) {
    box(-.43, 1.36, 0, 3.13, 1.32, 1.67, color, group, paint);
    const windshield = box(1.18, 1.38, 0, .045, .77, 1.47, 0x182830, group, glass);
    windshield.rotation.z = .12;
    for (const z of [-.85, .85]) box(.65, 1.38, z, .92, .63, .025, 0x182830, group, glass);
  } else {
    const cabin = mesh(cabinGeometry, 0x182830, group, glass); cabin.position.y = .93;
    box(-.18, 1.65, 0, 1.23, .045, 1.4, color, group, paint);
    for (const z of [-.765, .765]) {
      const backPillar = box(-1.2, 1.27, z, .08, .8, .065, color, group, paint); backPillar.rotation.z = -.58;
      const frontPillar = box(.81, 1.27, z, .07, .86, .065, color, group, paint); frontPillar.rotation.z = .72;
      box(-.25, 1.28, z, .07, .63, .055, 0x151e24, group);
      box(-.1, .97, z, 2.8, .055, .065, 0x1c252b, group);
      box(.56, .95, z * 1.28, .29, .15, .21, color, group, paint);
      for (const x of [-.95, .48]) {
        box(x, .85, z * 1.16, .23, .035, .035, 0xb9c0c5, group, { metalness: .85, roughness: .25 });
        line([[x - .12, .53, z * 1.18], [x - .12, .94, z * 1.18]], 0x30383e, false, group);
      }
    }
    cylinder(0, 1.74, 0, .16, .14, 0x202c32, group);
    cylinder(0, 1.82, 0, .13, .025, 0xb7cad0, group);
  }
  for (const x of [-1.4, 1.4]) for (const z of [-.92, .92]) {
    const tire = mesh(tireGeometry, 0x141719, group); tire.position.set(x, .4, z);
    const hub = cylinder(x, .4, z, .24, .19, 0x818b93, group); hub.rotation.x = Math.PI / 2;
    for (let spoke = 0; spoke < 5; spoke++) {
      const angle = spoke * Math.PI * 2 / 5;
      const rim = box(x + Math.cos(angle) * .1, .4 + Math.sin(angle) * .1, z + Math.sign(z) * .11, .2, .04, .025, 0xc0c8ce, group, { metalness: .85, roughness: .23 });
      rim.rotation.z = angle;
    }
  }
  for (const z of [-.62, .62]) {
    box(2.19, .78, z, .035, .08, .44, 0xe2f2ff, group, { emissive: 0xd1eaff, emissiveIntensity: 2.5 });
    box(-2.19, .78, z, .035, .075, .43, 0xa52825, group, { emissive: 0xe63428, emissiveIntensity: 1.5 });
  }
  box(2.2, .59, 0, .035, .18, .8, 0x141c22, group);
  box(-2.2, .56, 0, .035, .13, .47, 0xd1d4ca, group);
  return group;
}
const vehicleA = car(0xb86b3f), vehicleB = car(0x327f87);
const van = car(0xc4c6bd, true);
van.position.set(BLOCKER.x, 0, BLOCKER.z);
van.scale.set(1.09, 1, 1.24);
const traffic = [car(0x747a83), car(0x4b575a), car(0x4e607b)];
function person(color) {
  const group = new THREE.Group(); scene.add(group);
  cylinder(0, .63, 0, .13, .55, color, group);
  ball(0, 1.07, 0, .15, .18, .15, 0xb49377, group);
  box(-.085, .22, 0, .085, .46, .12, 0x596b66, group);
  box(.085, .22, 0, .085, .46, .12, 0x596b66, group);
  const arm = box(.19, .64, 0, .07, .4, .09, color, group); arm.rotation.z = .2;
  box(-.19, .64, 0, .07, .4, .09, color, group);
  return group;
}
const pedestrian = person(0xbf835d);
const walkers = [person(0x6c8a96), person(0x99906c), person(0x7c9472)];
function sensor(color) {
  const geometry = new THREE.CircleGeometry(12, 60);
  geometry.rotateX(-Math.PI / 2);
  const disc = mesh(geometry, color, scene, { transparent: true, opacity: .055, depthWrite: false });
  const ring = line(Array.from({ length: 81 }, (_, i) => [12 * Math.cos(i / 80 * Math.PI * 2), .15, 12 * Math.sin(i / 80 * Math.PI * 2)]), color, true);
  return { disc, ring };
}
const sensorA = sensor(0xc87851), sensorB = sensor(0x438d81);
const sightA = line([[0, .3, 0], [1, .3, 1]], 0xca7852, true);
const sightB = line([[0, .3, 0], [1, .3, 1]], 0x438d81);
const futureTrack = line([[0, .2, 0], [1, .2, 1]], 0x438d81, true);
const plannedPath = line([[0, .18, 0], [1, .18, 1]], 0xca7852, true);
const remoteRing = mesh(new THREE.RingGeometry(.5, .57, 40), 0x438d81, scene, { side: THREE.DoubleSide });
remoteRing.rotation.x = -Math.PI / 2;
const packetCurve = new THREE.QuadraticBezierCurve3(new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3());
const packetPath = line([[0, 0, 0], [1, 1, 1]], 0x438d81, true);
const packet = ball(0, 0, 0, .16, .16, .16, 0x3a8d7c);
packet.material = new THREE.MeshBasicMaterial({ color: 0x3a8d7c });
function updateLine(item, points) {
  let positions = item.geometry.getAttribute('position');
  if (positions.count !== points.length) {
    item.geometry.dispose();
    item.geometry = new THREE.BufferGeometry();
    positions = new THREE.BufferAttribute(new Float32Array(points.length * 3), 3);
    item.geometry.setAttribute('position', positions);
  }
  let changed = false;
  points.forEach((point, i) => {
    const [x, y, z] = point.isVector3 ? [point.x, point.y, point.z] : point;
    if (positions.getX(i) !== Math.fround(x) || positions.getY(i) !== Math.fround(y) || positions.getZ(i) !== Math.fround(z)) {
      positions.setXYZ(i, x, y, z); changed = true;
    }
  });
  if (changed) {
    positions.needsUpdate = true;
    item.geometry.computeBoundingSphere();
    if (item.material.isLineDashedMaterial) item.computeLineDistances();
  }
}

let panelKey = '';
let contentKey = '';
const state = { useRecording: Boolean(recording), time: 0, playing: !reducedMotion, communication: true, explore: false, chapter: -1, last: performance.now(), dirty: true };
const chapterButtons = CHAPTERS.map((chapter, i) => {
  const button = document.createElement('button');
  button.type = 'button';
  button.innerHTML = `<span>${String(i + 1).padStart(2, '0')}</span>${chapter.label}`;
  button.setAttribute('aria-label', `Chapter ${i + 1}: ${chapter.label}`);
  button.addEventListener('click', () => seek(chapter.start, true));
  $('chapters').append(button);
  return button;
});
const cameraPositions = [
  [[-32, 35, 38], [0, 0, 0]], [[-21, 13, 16], [-7, 0, -2]],
  [[18, 16, 8], [1, 0, -5]], [[-26, 28, 32], [-2, 0, -2]],
  [[-24, 23, 27], [-3, 0, -2]], [[-18, 14, 17], [-5, 0, -1]],
];
const desiredCamera = new THREE.Vector3(...cameraPositions[0][0]);
const desiredTarget = new THREE.Vector3(...cameraPositions[0][1]);
camera.position.copy(desiredCamera);
controls.target.copy(desiredTarget);
function seek(time, pause = false) {
  state.time = clamp(time, 0, DURATION);
  if (pause) state.playing = false;
  state.explore = false;
  controls.enabled = false;
  $('explore').setAttribute('aria-pressed', 'false');
  $('explore').querySelector('.button-label').textContent = 'Explore scene';
  state.dirty = true;
  updatePlayback();
}
function updatePlayback() {
  $('play').querySelector('.button-label').textContent = state.playing ? 'Pause' : 'Play';
  $('play').querySelector('use').setAttribute('href', `vendor/lucide/sprite.svg#${state.playing ? 'pause' : 'play'}`);
  $('play').setAttribute('aria-label', state.playing ? 'Pause story' : 'Play story');
}
function component(name, value, status = '', icon = 'scan-eye') {
  return `<div class="component"><span class="component-name"><span class="component-icon"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><use href="vendor/lucide/sprite.svg#${icon}"></use></svg></span>${name}</span><em class="${status}">${value}</em></div>`;
}
function recordedNarrative(frame) {
  if (!frame.recorded) return narrativeFor(frame);
  const selected = frame.selectedObjectId + 1;
  const chapters = [
    ['A recorded world. Two local histories.', `Held-out episode ${recording.metadata.episode_index}, seed ${recording.metadata.seed}. MPE2 supplies scripted particle motion; no driving controller is being evaluated.`],
    ['A has only its own observation history.', `Pedestrian 1 is ${frame.visibleA ? 'visible' : 'occluded'} to A. A learned observation encoder and local GRU produce object predictive states.`],
    ['B has a complementary local view.', `B ${frame.visibleB ? 'sees' : 'cannot see'} pedestrian 1 at this recorded tick. Its state is trained to forecast positions at 0.5, 1 and 2 seconds.`],
    [`B selects object ${selected}.`, 'The trained selector and encoder use B’s predictive states and A’s delivered context. Eight learned values are not human-named state coordinates.'],
    [frame.communication ? 'A real learned message. An accounted exchange.' : 'The incoming message is zeroed.', frame.communication ? '39 forward bytes + 71 receiver-context bytes = 110 bytes per tick. The animation is explanatory, not measured radio latency.' : 'Same B6 weights and recorded world; payload and selector are zeroed. This is an intervention, not a separately trained B0 baseline.'],
    [frame.communication ? 'The learned predictive state changes.' : 'Message zeroed: the local prediction remains.', `Pedestrian 1 forecast ADE: ${frame.beforeADE.toFixed(2)} m with zero message → ${frame.afterADE.toFixed(2)} m with the recorded message. ${frame.afterADE < frame.beforeADE ? 'Lower error at this tick.' : 'No improvement at this tick.'} This episode is not the aggregate result.`],
  ];
  const [title, copy] = chapters[frame.chapter];
  return { ...CHAPTERS[frame.chapter], title, copy };
}
function updatePanel(frame) {
  const i = frame.chapter;
  const show = i === 1 || i === 2 || i === 3 || i === 4 || i === 5;
  $('representation').hidden = !show;
  document.querySelector('.legend').hidden = show;
  $('world').setAttribute('aria-label', `Illustrative neighborhood. A ${frame.visibleA ? 'sees' : 'cannot see'} the pedestrian. B ${frame.visibleB ? 'sees' : 'cannot see'} the pedestrian. ${frame.recorded ? (frame.received ? 'A fuses B’s learned message into its predictive state.' : 'The incoming learned message is zeroed.') : (frame.received ? 'A has received B’s track.' : 'A has not received a track.')}`);
  const key = `${i}:${frame.simulationTime}:${frame.received}:${frame.communication}:${frame.recorded}`;
  if (!show || key === panelKey) return;
  panelKey = key;
  const sender = i >= 2 && i <= 4;
  const fused = !sender && frame.received;
  const visible = sender ? frame.visibleB : frame.visibleA;
  $('agent-tag').textContent = sender ? 'B' : 'A';
  $('agent-tag').className = `agent-tag${sender ? ' sender' : ''}`;
  $('representation-title').textContent = i === 3 || i === 4 ? 'What B chooses to send' : fused ? 'What A knows now' : `What ${sender ? 'B' : 'A'} knows`;
  $('components').innerHTML = component(frame.recorded ? 'Route heading' : 'Road geometry', frame.recorded ? 'ego input' : 'local map', '', 'route')
    + component('Traffic signal', frame.recorded && !(sender ? frame.observationB[4] : frame.observationA[4]) ? 'red · exogenous' : frame.recorded ? 'green · exogenous' : 'green', '', 'traffic-cone')
    + component('Ego motion', sender ? 'northbound' : 'eastbound', '', 'navigation')
    + component('Pedestrian', fused ? (frame.recorded ? 'prediction fused' : 'received from B') : visible ? 'directly observed' : 'not observed', fused ? 'shared' : visible ? '' : 'missing', 'person-standing')
    + (frame.recorded ? component('Forecast horizon', '0.5 / 1 / 2 s', '', 'scan-eye') : component('Future crossing', fused || sender ? 'route overlap' : 'unknown', fused || sender ? 'shared' : 'missing', 'scan-eye'));
  document.querySelector('.embedding-top span:first-child').textContent = frame.recorded ? 'Learned object state' : 'Illustrative embedding';
  document.querySelector('.embedding-top span:last-child').textContent = frame.recorded ? 'GRU48 → token16' : '12 features → 16 values';
  const values = sender ? frame.embeddingB : frame.embeddingA;
  const magnitude = frame.recorded ? Math.max(1, ...values.map(Math.abs)) : 1;
  if (!$('embedding').children.length) values.forEach(() => $('embedding').append(document.createElement('span')));
  values.forEach((value, j) => {
    const cell = $('embedding').children[j];
    cell.style.background = value >= 0 ? `rgba(67,141,129,${.12 + Math.abs(value) / magnitude * .78})` : `rgba(202,120,82,${.12 + Math.abs(value) / magnitude * .78})`;
    cell.title = `${frame.recorded ? 'Learned state' : 'Fixed projection'} value ${j}: ${value.toFixed(3)}`;
    cell.className = fused && Math.abs(value - frame.embeddingALocal[j]) > .015 ? 'changed' : '';
  });
  $('pipeline-end').textContent = i === 3 || i === 4 ? 'select → send' : fused ? 'fuse → predict' : 'predict';
  $('representation-note').textContent = i === 3 || i === 4
    ? `${frame.needsTrack ? 'Route overlap + missing observation' : 'No missing route-relevant track'} → ${frame.packet.length} float32 values (${frame.packet.length * 4} B). Rule-selected; no learned gate. Headers and receiver-context cost excluded.`
    : 'Fixed projection, not a trained latent. Colors show values, not semantic dimensions.';
  if (frame.recorded) {
    $('representation-note').textContent = i === 3 || i === 4
      ? `Learned object ${frame.selectedObjectId + 1} selection: 8 float32 values. 39 B forward + 71 B context. No per-dimension semantic claim.`
      : 'Learned object predictive state, not an observation embedding. Fusion is per tick; it does not feed the next GRU update.';
    const messageVisible = i === 3 || i === 4 || frame.received;
    $('raw-values').textContent = `Test episode ${recording.metadata.episode_index}, tick ${frame.tick}, seed ${recording.metadata.seed}\nObservation: [${(sender ? frame.observationB : frame.observationA).map(v => v.toFixed(3)).join(', ')}]\nObservation embedding24: [${(sender ? frame.rawEmbeddingB : frame.rawEmbeddingA).map(v => v.toFixed(3)).join(', ')}]\nObject state16: [${values.map(v => v.toFixed(3)).join(', ')}]\n${messageVisible ? `Message8: [${frame.packet.map(v => v.toFixed(3)).join(', ')}]\nSelected object: ${frame.selectedObjectId + 1}\nApplication bytes: 39 forward + 71 context` : 'No incoming message applied'}\nPedestrian 1 ADE zero/normal: ${frame.beforeADE.toFixed(3)} / ${frame.afterADE.toFixed(3)} m\nSources: ${JSON.stringify(recording.metadata.sources, null, 2)}\nSame B6 weights, zero-message intervention. Not B0. No trained driving or radio measurement.`;
    return;
  }
  const hasPacket = i === 3 || i === 4 || frame.received;
  const packetText = hasPacket ? `${sender ? 'Selected message' : 'Received message'}: [${frame.packet.map(v => v.toFixed(2)).join(', ')}]\nFields: pedestrian x, z, vx, vz` : 'Message: none received';
  $('raw-values').textContent = `Embedding: [${values.map(v => v.toFixed(3)).join(', ')}]\n${packetText}\nCoordinates: illustrative scene units\nHorizon: 12 scene seconds\nNot a learned model or measured driving result.`;
}
function updateFrame() {
  const frame = state.useRecording ? recordedAt(recording, state.time, state.communication) : storyAt(state.time, state.communication);
  const i = frame.chapter;
  if (`${i}:${frame.communication}:${frame.recorded}:${frame.recorded ? frame.tick : 0}` !== contentKey) {
    contentKey = `${i}:${frame.communication}:${frame.recorded}:${frame.recorded ? frame.tick : 0}`;
    state.chapter = i;
    const chapter = recordedNarrative(frame);
    $('chapter-number').textContent = `${String(i + 1).padStart(2, '0')} / 06 — ${chapter.label}`;
    $('title').textContent = chapter.title;
    $('copy').textContent = chapter.copy;
    $('announcement').textContent = `${chapter.title} ${chapter.copy}`;
    chapterButtons.forEach((button, j) => j === i ? button.setAttribute('aria-current', 'step') : button.removeAttribute('aria-current'));
    desiredCamera.set(...cameraPositions[i][0]);
    desiredTarget.set(...cameraPositions[i][1]);
    if (reducedMotion) { camera.position.copy(desiredCamera); controls.target.copy(desiredTarget); }
  }
  desiredCamera.set(...cameraPositions[i][0]);
  desiredTarget.set(...cameraPositions[i][1]);
  if ((i === 1 || i === 2) && !reducedMotion) {
    const retract = clamp((state.time - CHAPTERS[i + 1].start + 2.5) / 2.5, 0, 1);
    desiredCamera.lerp(new THREE.Vector3(...cameraPositions[0][0]), retract);
    desiredTarget.lerp(new THREE.Vector3(...cameraPositions[0][1]), retract);
  }
  const mobile = innerWidth < 720;
  if (mobile && !state.explore) {
    desiredCamera.multiplyScalar(2.05);
    // Vertical composition leaves room for narrative above and inspection below.
    desiredTarget.y = -4;
  }
  document.querySelector('.concept').textContent = frame.recorded ? 'RECORDED SYNTHETIC STUDY · NOT TRAINED DRIVING' : 'CONCEPT SCENE · NOT TRAINED DRIVING';
  const blocker = frame.recorded ? recording.blocker : BLOCKER;
  van.position.set(blocker.x, 0, blocker.z);
  van.scale.set(blocker.halfX / 2.2, 1, blocker.halfZ / .925);
  signals.forEach((bulbs, agent) => {
    const green = !frame.recorded || (agent ? frame.observationB[4] : frame.observationA[4]) > .5;
    bulbs.forEach((bulb, light) => {
      const active = light === (green ? 2 : 0);
      const color = active ? (green ? 0x6cd7a1 : 0xed5a54) : 0x293236;
      bulb.material = material(color, { emissive: color, emissiveIntensity: active ? 1.5 : 0 });
    });
  });
  vehicleA.position.set(frame.a.x, 0, frame.a.z);
  vehicleB.position.set(frame.b.x, 0, frame.b.z); vehicleB.rotation.y = -Math.PI / 2;
  pedestrian.position.set(frame.pedestrian.x, 0, frame.pedestrian.z);
  traffic[0].position.set(18 - frame.simulationTime * .8, 0, -1.85); traffic[0].rotation.y = Math.PI;
  traffic[1].position.set(-22 + frame.simulationTime * .6, 0, 2.1);
  traffic[2].position.set(-1.85, 0, 17 - frame.simulationTime * .5); traffic[2].rotation.y = Math.PI / 2;
  traffic.forEach(car => { car.visible = !frame.recorded; });
  walkers.forEach((walker, j) => {
    walker.visible = !frame.recorded || j < 2;
    if (frame.recorded && j < 2) walker.position.set(frame.objects[j + 1].x, 0, frame.objects[j + 1].z);
    else walker.position.set(-17 + j * 15 + frame.simulationTime * .15, 0, j % 2 ? -4.25 : 4.25);
  });
  for (const [sensor, ego, active] of [[sensorA, frame.a, i === 1 || i === 5], [sensorB, frame.b, i >= 2 && i <= 4]]) {
    sensor.disc.position.set(ego.x, .12, ego.z); sensor.ring.position.set(ego.x, 0, ego.z);
    const sensorScale = frame.recorded ? recording.metadata.sensor_range / 12 : 1;
    sensor.disc.scale.setScalar(sensorScale); sensor.ring.scale.setScalar(sensorScale);
    sensor.disc.visible = sensor.ring.visible = active;
  }
  sightA.visible = i === 1;
  sightB.visible = i >= 2 && i <= 4;
  updateLine(sightA, [[frame.a.x, .2, frame.a.z], [frame.pedestrian.x, .2, frame.pedestrian.z]]);
  updateLine(sightB, [[frame.b.x, .2, frame.b.z], [frame.pedestrian.x, .2, frame.pedestrian.z]]);
  futureTrack.visible = (i >= 3 && i <= 4) || (i === 5 && (frame.recorded || frame.received));
  updateLine(futureTrack, frame.recorded ? frame.activePredictions[0].map(([x, z]) => [x, .2, z]) : [[frame.pedestrian.x, .2, frame.pedestrian.z], [frame.future.x, .2, frame.future.z]]);
  remoteRing.visible = frame.received && !frame.recorded;
  remoteRing.position.set(frame.pedestrian.x, .17, frame.pedestrian.z);
  plannedPath.visible = i === 5 && !frame.recorded;
  updateLine(plannedPath, [[frame.a.x, .22, frame.a.z], [frame.prediction.stopX, .22, frame.a.z]]);
  packetCurve.v0.set(frame.b.x, 1.5, frame.b.z);
  packetCurve.v1.set((frame.a.x + frame.b.x) / 2, 7, (frame.a.z + frame.b.z) / 2);
  packetCurve.v2.set(frame.a.x, 1.5, frame.a.z);
  const sending = i === 4 && frame.communication && frame.packet.length > 0;
  packet.visible = packetPath.visible = sending;
  updateLine(packetPath, packetCurve.getPoints(48));
  const phase = clamp((state.time - 39) / 8, 0, 1);
  packet.position.copy(packetCurve.getPoint(phase));
  $('label-message').hidden = !sending;
  $('pedestrian-state').textContent = frame.received ? (frame.recorded ? 'forecast fused' : 'shared with A') : frame.visibleA ? 'visible to A' : 'hidden from A';
  $('timeline').value = state.time;
  $('time').textContent = formatTime(state.time);
  updatePanel(frame);
  state.dirty = false;
  return frame;
}
function positionLabel(id, position, height) {
  const projected = new THREE.Vector3(position.x, height, position.z).project(camera);
  const element = $(id);
  element.style.left = `${(projected.x + 1) / 2 * renderer.domElement.clientWidth}px`;
  element.style.top = `${(1 - projected.y) / 2 * renderer.domElement.clientHeight}px`;
  element.style.visibility = projected.z > 1 || projected.z < -1 ? 'hidden' : 'visible';
}
function resize() {
  const world = $('world');
  camera.aspect = world.clientWidth / world.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(world.clientWidth, world.clientHeight);
  state.dirty = true;
}
window.addEventListener('resize', resize);
$('recorded').addEventListener('click', () => {
  if (!recording) return;
  state.useRecording = !state.useRecording;
  $('recorded').setAttribute('aria-pressed', String(state.useRecording));
  panelKey = ''; contentKey = ''; state.dirty = true;
  $('announcement').textContent = state.useRecording ? 'Recorded learned model outputs. Synthetic held-out test, not driving control.' : 'Conceptual fixed-projection illustration.';
});
$('play').addEventListener('click', () => {
  if (state.time >= DURATION) seek(0);
  state.playing = !state.playing;
  if (state.playing && state.explore) seek(state.time);
  updatePlayback();
});
$('restart').addEventListener('click', () => { seek(0); state.playing = !reducedMotion; updatePlayback(); });
$('next').addEventListener('click', () => seek(CHAPTERS[Math.min(state.chapter + 1, CHAPTERS.length - 1)].start, true));
$('timeline').addEventListener('input', event => seek(Number(event.target.value), true));
$('communication').addEventListener('click', () => {
  state.communication = !state.communication;
  $('communication').setAttribute('aria-pressed', String(state.communication));
  $('communication').querySelector('.button-label').textContent = state.communication ? 'Message on' : 'Message off';
  $('announcement').textContent = state.communication ? 'Message enabled. Same world and time.' : 'Message disabled. Same world and time; A keeps its local representation.';
  state.dirty = true;
});
$('explore').addEventListener('click', () => {
  state.explore = !state.explore; state.playing = false;
  controls.enabled = state.explore;
  $('explore').setAttribute('aria-pressed', String(state.explore));
  $('explore').querySelector('.button-label').textContent = state.explore ? 'Return to story' : 'Explore scene';
  if (!state.explore) { desiredCamera.set(...cameraPositions[state.chapter][0]); desiredTarget.set(...cameraPositions[state.chapter][1]); }
  updatePlayback();
});
$('fullscreen').hidden = !document.fullscreenEnabled;
$('fullscreen').addEventListener('click', async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.querySelector('main').requestFullscreen();
  } catch { $('announcement').textContent = 'Fullscreen is unavailable in this window.'; }
});
document.addEventListener('fullscreenchange', () => {
  const active = Boolean(document.fullscreenElement);
  $('fullscreen').setAttribute('aria-pressed', String(active));
  $('fullscreen').setAttribute('aria-label', active ? 'Exit fullscreen' : 'Enter fullscreen');
  $('fullscreen').querySelector('.button-label').textContent = active ? 'Exit fullscreen' : 'Fullscreen';
  $('fullscreen').querySelector('use').setAttribute('href', `vendor/lucide/sprite.svg#${active ? 'minimize' : 'maximize'}`);
  resize();
});
window.addEventListener('keydown', event => {
  if (event.target.closest('button, input, select, summary, a, textarea') || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.code === 'Space') { event.preventDefault(); $('play').click(); }
  if (event.code === 'ArrowRight' || event.code === 'ArrowLeft') { event.preventDefault(); seek(state.time + (event.code === 'ArrowRight' ? 1 : -1), true); }
  if (event.code === 'Home') { event.preventDefault(); $('restart').click(); }
  if (event.code === 'KeyC') $('communication').click();
});
renderer.domElement.addEventListener('webglcontextlost', event => {
  event.preventDefault(); state.playing = false; updatePlayback();
  document.querySelectorAll('button, input').forEach(control => { control.disabled = true; });
  $('error').hidden = false; $('error-copy').textContent = 'The WebGL context was lost. Reload this page or open the recorded evidence.';
});
resize(); updatePlayback();
let currentFrame = updateFrame();
renderer.setAnimationLoop(now => {
  const dt = Math.min((now - state.last) / 1000, .1); state.last = now;
  if (state.playing) {
    state.time = Math.min(state.time + dt, DURATION); state.dirty = true;
    if (state.time >= DURATION) { state.playing = false; updatePlayback(); }
  }
  if (state.dirty) currentFrame = updateFrame();
  if (!state.explore) {
    const alpha = reducedMotion ? 1 : 1 - Math.exp(-dt * 2.5);
    camera.position.lerp(desiredCamera, alpha);
    controls.target.lerp(desiredTarget, alpha);
  }
  controls.update();
  positionLabel('label-a', currentFrame.a, 2.2);
  positionLabel('label-b', currentFrame.b, 2.2);
  positionLabel('label-pedestrian', currentFrame.pedestrian, 1.7);
  positionLabel('label-message', { x: packet.position.x, z: packet.position.z }, packet.position.y + .7);
  renderer.render(scene, camera);
});
$('loading').hidden = true;
