import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/RoomEnvironment.js';
import { BLOCKER, CHAPTERS, DURATION, MESSAGE_TIME, clamp, formatTime, narrativeFor, storyAt } from './story-state.mjs';
import { recordedAt, validateRecording } from './vehicle-recording.mjs';
import { VILLA_SURFACES, TRAFFIC_SIGNAL_YAW, WEST_STOP_LINE, trafficPresentation, inspectionAgent, sharedPedestrianEstimate, inspectionTransition, locallyVisible, applyInspectionFog } from './vehicle-view.mjs';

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
controls.enableDamping = false;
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
const inspectionUniforms = {
  inspectionEnabled: { value: 0 }, inspectionEgo: { value: new THREE.Vector2() },
  inspectionBounds: { value: new THREE.Vector4() }, inspectionRange: { value: 18 },
  inspectionColor: { value: new THREE.Color(0x101820) },
};
const materials = new Map();
function material(color, options = {}) {
  const key = `${color}:${JSON.stringify(options)}`;
  if (!materials.has(key)) {
    const { physical, ...properties } = options;
    const Material = physical ? THREE.MeshPhysicalMaterial : THREE.MeshStandardMaterial;
    const surface = new Material({ color, roughness: .8, ...properties });
    applyInspectionFog(surface, inspectionUniforms);
    materials.set(key, surface);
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
  applyInspectionFog(mat, inspectionUniforms);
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
  box(0, VILLA_SURFACES.lawnY, 0, 9, VILLA_SURFACES.lawnHeight, 10, 0x39443a, group);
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
  box(0, VILLA_SURFACES.pathY, 3.2, 1.35, VILLA_SURFACES.pathHeight, 2.6, 0x858c87, group);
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
  box(side * -WEST_STOP_LINE, .09, 1.8, .12, .02, 3.1, 0xc6c8bd);
  box(1.8, .095, side * -WEST_STOP_LINE, 3.1, .02, .12, 0xc6c8bd);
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
const signals = [signal(-4.4, 4.4, TRAFFIC_SIGNAL_YAW.a), signal(4.4, -4.4, TRAFFIC_SIGNAL_YAW.b)];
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
  // One material per car, reused by its rear, wraparound and high-mounted lamps.
  const brakeMaterial = new THREE.MeshStandardMaterial({ color: 0x681f20,
    emissive: 0xe63428, emissiveIntensity: .08, roughness: .45, toneMapped: false });
  applyInspectionFog(brakeMaterial, inspectionUniforms);
  group.userData.brakeLamps = [];
  for (const z of [-.62, .62]) {
    box(2.19, .78, z, .035, .08, .44, 0xe2f2ff, group, { emissive: 0xd1eaff, emissiveIntensity: 2.5 });
    const lamp = box(-2.19, .78, z, .07, .14, .48, 0xa52825, group);
    const wrap = box(-2.04, .78, Math.sign(z) * .87, .3, .14, .05, 0xa52825, group);
    for (const bulb of [lamp, wrap]) {
      bulb.material = brakeMaterial; group.userData.brakeLamps.push(bulb);
    }
  }
  if (!van) {
    const highLamp = box(-.87, 1.69, 0, .08, .06, .65, 0xa52825, group);
    highLamp.material = brakeMaterial; group.userData.brakeLamps.push(highLamp);
  }
  box(2.2, .59, 0, .035, .18, .8, 0x141c22, group);
  box(-2.2, .56, 0, .035, .13, .47, 0xd1d4ca, group);
  return group;
}
const vehicleA = car(0xb86b3f), vehicleB = car(0x327f87);
for (const vehicle of [vehicleA, vehicleB]) {
  const glow = new THREE.PointLight(0xff2010, 0, 3, 2);
  glow.position.set(-2.35, .55, 0); vehicle.add(glow);
  vehicle.userData.brakeGlow = glow;
}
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
const sharedPedestrian = person(0x65cebc);
// A labeled belief overlay, not another sensed pedestrian. It remains legible
// through fog and occluders without exposing hidden scene geometry.
const sharedMaterial = new THREE.MeshBasicMaterial({ color: 0x65cebc, transparent: true,
  opacity: .72, depthTest: false, depthWrite: false, fog: false });
sharedPedestrian.traverse(part => {
  if (part.isMesh) { part.material = sharedMaterial; part.renderOrder = 20; part.castShadow = false; }
});
sharedPedestrian.visible = false;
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
remoteRing.material = new THREE.MeshBasicMaterial({ color: 0x65cebc, transparent: true,
  opacity: .8, side: THREE.DoubleSide, depthTest: false, depthWrite: false, fog: false });
remoteRing.renderOrder = 20;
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
const state = { useRecording: Boolean(recording), time: 0, playing: !reducedMotion, inspection: null, inspectionRestore: null, communication: true, explore: false, chapter: -1, last: performance.now(), dirty: true };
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
let savedInspectionCamera = null;
function inspectVehicle(agent) {
  if (!state.inspection && agent) savedInspectionCamera = { position: camera.position.clone(), target: controls.target.clone() };
  Object.assign(state, inspectionTransition(state, agent));
  if (!state.inspection && savedInspectionCamera) {
    camera.position.copy(savedInspectionCamera.position); controls.target.copy(savedInspectionCamera.target);
    savedInspectionCamera = null;
  }
  controls.enabled = state.explore;
  controls.enableDamping = !reducedMotion && state.explore;
  $('explore').setAttribute('aria-pressed', String(state.explore));
  $('explore').querySelector('.button-label').textContent = state.explore ? 'Return to story' : 'Explore scene';
  $('return-view').hidden = !state.inspection;
  $('label-a').setAttribute('aria-pressed', String(state.inspection === 'a'));
  $('label-b').setAttribute('aria-pressed', String(state.inspection === 'b'));
  $('announcement').textContent = state.inspection ? `Vehicle ${state.inspection.toUpperCase()} view. Story paused. Click again or press Escape to return.` : 'Back to the story at the same moment.';
  panelKey = ''; state.dirty = true; state.last = performance.now();
  updatePlayback();
}
function applyVehicleInspection(frame) {
  const agent = inspectionAgent(frame, state);
  const shared = sharedPedestrianEstimate(frame, agent);
  sharedPedestrian.visible = Boolean(shared);
  $('label-shared').hidden = !shared;
  inspectionUniforms.inspectionEnabled.value = agent ? 1 : 0;
  $('inspection-hint').textContent = agent ? `${agent.toUpperCase()}’s view${shared ? ' + information from B' : ''} · ${state.inspection ? 'click again to return' : 'click a car to inspect'}` : 'Click a car to see what it sees';
  $('label-a').hidden = false; $('label-b').hidden = false; $('label-pedestrian').hidden = false;
  if (!agent) return;
  const ego = frame[agent], range = frame.recorded ? recording.metadata.sensor_range : 18;
  const blocker = frame.blocker || BLOCKER;
  inspectionUniforms.inspectionEgo.value.set(ego.x, ego.z);
  inspectionUniforms.inspectionBounds.value.set(blocker.x - blocker.halfX, blocker.z - blocker.halfZ, blocker.x + blocker.halfX, blocker.z + blocker.halfZ);
  inspectionUniforms.inspectionRange.value = range;
  desiredTarget.set(ego.x, 0, ego.z);
  desiredCamera.set(ego.x - 10, 12, ego.z + 15);
  if (innerWidth < 720) desiredCamera.set(ego.x - 13, 17, ego.z + 21);
  // Fog is geometric local visibility, not the decoded predictive belief.
  const actors = [[vehicleA, frame.a], [vehicleB, frame.b], [pedestrian, frame.pedestrian],
    ...walkers.map((walker, j) => [walker, { x: walker.position.x, z: walker.position.z }]),
    ...traffic.map(car => [car, { x: car.position.x, z: car.position.z }])];
  actors.forEach(([object, point]) => { object.visible = object.visible && locallyVisible(frame, agent, point, range); });
  $('label-pedestrian').hidden = !pedestrian.visible;
  $('label-a').hidden = !vehicleA.visible; $('label-b').hidden = !vehicleB.visible;
  sensorA.disc.visible = sensorA.ring.visible = agent === 'a';
  sensorB.disc.visible = sensorB.ring.visible = agent === 'b';
  for (const sensor of [sensorA, sensorB]) { sensor.disc.scale.setScalar(range / 12); sensor.ring.scale.setScalar(range / 12); }
  sightA.visible = sightB.visible = futureTrack.visible = remoteRing.visible = plannedPath.visible = packet.visible = packetPath.visible = false;
  $('label-message').hidden = true;
  if (shared) {
    sharedPedestrian.position.set(shared.x, 0, shared.z);
    remoteRing.visible = true; remoteRing.position.set(shared.x, .17, shared.z);
    $('label-shared').textContent = shared.label;
  }
  if (reducedMotion) { camera.position.copy(desiredCamera); controls.target.copy(desiredTarget); }
}
function seek(time, pause = false) {
  if (state.inspection) inspectVehicle(null);
  state.time = clamp(time, 0, DURATION);
  if (pause) state.playing = false;
  state.explore = false;
  controls.enabled = false; controls.enableDamping = false;
  $('explore').setAttribute('aria-pressed', 'false');
  $('explore').querySelector('.button-label').textContent = 'Explore scene';
  state.dirty = true;
  updatePlayback();
}
function updatePlayback() {
  $('play').querySelector('.button-label').textContent = state.inspection ? 'Return to story' : state.playing ? 'Pause' : 'Play';
  $('play').querySelector('use').setAttribute('href', `vendor/lucide/sprite.svg#${state.playing ? 'pause' : 'play'}`);
  $('play').setAttribute('aria-label', state.inspection ? 'Return from vehicle view' : state.playing ? 'Pause story' : 'Play story');
}
function component(name, value, status = '', icon = 'scan-eye') {
  return `<div class="component"><span class="component-name"><span class="component-icon"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><use href="vendor/lucide/sprite.svg#${icon}"></use></svg></span>${name}</span><em class="${status}">${value}</em></div>`;
}
function recordedNarrative(frame) {
  if (!frame.recorded) return narrativeFor(frame);
  if (frame.illustratedEnding) return { ...CHAPTERS[frame.chapter], title: 'Room for the pedestrian.', copy: 'A stops as the pedestrian crosses in front. This ending is illustrated, not learned driving.' };
  const chapters = [
    ['Same street. Different views.', 'Each car sees only part of the street.'],
    ['A misses the pedestrian.', 'The van blocks A’s view. Its picture of the street has a gap.'],
    ['B can see them.', 'B has a clearer view of the pedestrian approaching the road.'],
    ['B picks something to share.', `B selects information about pedestrian ${frame.selectedObjectId + 1}.`],
    [frame.communication ? 'A heads-up from B.' : 'No heads-up this time.', frame.communication ? 'A receives B’s selected information.' : 'The message is off. A must rely on its own view.'],
    [frame.communication ? 'A updates its picture.' : 'A keeps its own picture.', frame.communication ? 'The dashed line shows where A now expects the pedestrian to go.' : 'Without B’s message, A can only use its own information.'],
  ];
  const [title, copy] = chapters[frame.chapter];
  return { ...CHAPTERS[frame.chapter], title, copy };
}
function updatePanel(frame) {
  const i = frame.chapter;
  const viewAgent = inspectionAgent(frame, state);
  const show = Boolean(viewAgent) || (!frame.illustratedEnding && i > 0);
  $('representation').hidden = !show;
  document.querySelector('.legend').hidden = show;
  $('world').setAttribute('aria-label', frame.illustratedEnding ? 'Scripted ending, not recorded driving. A slows and stops before the pedestrian crossing.' : `Illustrative neighborhood. A ${frame.visibleA ? 'sees' : 'cannot see'} the pedestrian. B ${frame.visibleB ? 'sees' : 'cannot see'} the pedestrian. ${frame.recorded ? (frame.received ? 'A fuses B’s learned message into its predictive state.' : 'The incoming learned message is zeroed.') : (frame.received ? 'A has received B’s track.' : 'A has not received a track.')}`);
  const key = `${i}:${frame.recorded ? frame.tick : Math.floor(frame.simulationTime * 10)}:${frame.received}:${frame.communication}:${frame.recorded}:${viewAgent}:${frame.visibleA}:${frame.visibleB}:${frame.illustratedEnding ? Math.floor(frame.time * 10) : 0}`;
  if (!show || key === panelKey) return;
  panelKey = key;
  const sender = viewAgent ? viewAgent === 'b' : i >= 2 && i <= 4;
  const fused = !sender && frame.received;
  const visible = sender ? frame.visibleB : frame.visibleA;
  const shared = sharedPedestrianEstimate(frame, viewAgent);
  $('embedding').hidden = Boolean(frame.illustratedEnding);
  document.querySelector('.embedding-top').hidden = Boolean(frame.illustratedEnding);
  if (frame.illustratedEnding) {
    $('agent-tag').textContent = sender ? 'B' : 'A';
    $('representation-title').textContent = `Through ${sender ? 'B' : 'A'}’s eyes`;
    $('components').innerHTML = component('Pedestrian', visible ? 'in view' : 'out of sight', visible ? '' : 'missing', 'person-standing')
      + component('Vehicle A', frame.a.vx > .05 ? 'slowing for the crossing' : 'stopped before the crossing', '', 'route');
    $('representation-note').textContent = 'This ending is a scripted illustration. Recorded model summaries and forecasts stop at 15 seconds.';
    $('embedding-caption').textContent = 'Clear areas are directly visible. Fog hides what this car cannot see.';
    $('raw-values').textContent = 'Illustrated continuation, not recorded model output or driving control.';
    return;
  }
  $('agent-tag').textContent = sender ? 'B' : 'A';
  $('agent-tag').className = `agent-tag${sender ? ' sender' : ''}`;
  $('representation-title').textContent = viewAgent ? shared ? 'A’s view + B’s information' : `Through ${sender ? 'B' : 'A'}’s eyes` : i === 3 || i === 4 ? 'B’s message to A' : fused ? 'A’s updated picture' : `${sender ? 'B' : 'A'}’s view`;
  $('components').innerHTML = component('Direction', sender ? 'toward the crossing' : 'along the street', '', 'route')
    + component('Traffic light', frame.recorded && !(sender ? frame.observationB[4] : frame.observationA[4]) ? 'red' : 'green', '', 'traffic-cone')
    + component('Pedestrian', visible ? 'in view' : shared ? 'shown using B’s information' : fused ? 'estimate updated · out of sight' : 'out of sight', fused ? 'shared' : visible ? '' : 'missing', 'person-standing')
    + component('Looking ahead', frame.recorded ? 'the next 2 seconds' : fused || sender ? 'possible crossing' : 'incomplete picture', fused ? 'shared' : '', 'scan-eye');
  document.querySelector('.embedding-top span:first-child').textContent = 'The car’s internal summary';
  const summaryObject = frame.recorded && sender && (i === 3 || i === 4) ? frame.selectedObjectId : 0;
  document.querySelector('.embedding-top span:last-child').textContent = `pedestrian ${summaryObject + 1}`;
  $('embedding').setAttribute('aria-label', 'Sixteen numbers forming a combined summary; outlined cells changed after a message.');
  const values = sender ? (frame.recorded ? frame.recordedFrame.statesB[summaryObject] : frame.embeddingB) : frame.embeddingA;
  const magnitude = frame.recorded ? Math.max(1, ...values.map(Math.abs)) : 1;
  if (!$('embedding').children.length) values.forEach(() => $('embedding').append(document.createElement('span')));
  values.forEach((value, j) => {
    const cell = $('embedding').children[j];
    cell.style.background = value >= 0 ? `rgba(67,141,129,${.12 + Math.abs(value) / magnitude * .78})` : `rgba(202,120,82,${.12 + Math.abs(value) / magnitude * .78})`;
    cell.title = `${frame.recorded ? 'Learned state' : 'Fixed projection'} value ${j}: ${value.toFixed(3)}`;
    cell.className = fused && Math.abs(value - frame.embeddingALocal[j]) > .015 ? 'changed' : '';
  });
  $('pipeline-end').textContent = i === 3 || i === 4 ? 'share' : fused ? 'update → look ahead' : 'look ahead';
  $('representation-note').textContent = 'These colors are a combined number summary, not a picture. No square means “pedestrian” or “speed” by itself. Outlined squares changed after B’s message.';
  $('embedding-caption').textContent = viewAgent ? shared ? `${shared.label}. Mint shows shared knowledge, not direct sight. Fog still hides unknown surroundings.` : 'Clear areas are directly visible. A message can add a labeled pedestrian estimate behind the fog.' : fused ? 'New information from B changes A’s summary.' : 'Seeing more can change this summary. Click a car to explore its view.';
  if (frame.recorded) {
    const messageVisible = i === 3 || i === 4 || frame.received;
    $('raw-values').textContent = `Test episode ${recording.metadata.episode_index}, tick ${frame.tick}, seed ${recording.metadata.seed}\nObservation: [${(sender ? frame.observationB : frame.observationA).map(v => v.toFixed(3)).join(', ')}]\nObservation embedding24: [${(sender ? frame.rawEmbeddingB : frame.rawEmbeddingA).map(v => v.toFixed(3)).join(', ')}]\nPedestrian ${summaryObject + 1} state16: [${values.map(v => v.toFixed(3)).join(', ')}]\n${messageVisible ? `Message8: [${frame.packet.map(v => v.toFixed(3)).join(', ')}]\nSelected object: ${frame.selectedObjectId + 1}\nApplication bytes: 39 forward + 71 context` : 'No incoming message applied'}\nPedestrian 1 ADE zero/normal: ${frame.beforeADE.toFixed(3)} / ${frame.afterADE.toFixed(3)} m\nSources: ${JSON.stringify(recording.metadata.sources, null, 2)}\nSame B6 weights, zero-message intervention. Not B0. Display traffic/blocker are scripted, not the source experiment geometry. No trained driving or radio measurement.`;
    return;
  }
  const hasPacket = i === 3 || i === 4 || frame.received;
  const packetText = hasPacket ? `${sender ? 'Selected message' : 'Received message'}: [${frame.packet.map(v => v.toFixed(2)).join(', ')}]\nFields: pedestrian x, z, vx, vz` : 'Message: none received';
  $('raw-values').textContent = `Embedding: [${values.map(v => v.toFixed(3)).join(', ')}]\n${packetText}\nCoordinates: illustrative scene units\nHorizon: 12 scene seconds\nNot a learned model or measured driving result.`;
}
function updateFrame() {
  const sourceFrame = state.useRecording ? recordedAt(recording, state.time, state.communication) : storyAt(state.time, state.communication);
  const frame = trafficPresentation(sourceFrame);
  const i = frame.chapter;
  if (`${i}:${frame.communication}:${frame.recorded}:${frame.illustratedEnding}:${frame.visibleA}:${frame.recorded ? frame.tick : 0}` !== contentKey) {
    contentKey = `${i}:${frame.communication}:${frame.recorded}:${frame.illustratedEnding}:${frame.visibleA}:${frame.recorded ? frame.tick : 0}`;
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
    const retract = clamp((state.time - CHAPTERS[i + 1].start + .4) / .4, 0, 1);
    desiredCamera.lerp(new THREE.Vector3(...cameraPositions[0][0]), retract);
    desiredTarget.lerp(new THREE.Vector3(...cameraPositions[0][1]), retract);
  }
  if (i === 5) {
    const settle = clamp((state.time - (DURATION - .8)) / .8, 0, 1);
    desiredCamera.lerp(new THREE.Vector3(...cameraPositions[3][0]), settle);
    desiredTarget.lerp(new THREE.Vector3(...cameraPositions[3][1]), settle);
  }
  const mobile = innerWidth < 720;
  if (mobile && !state.explore) {
    desiredCamera.multiplyScalar(2.05);
    // Vertical composition leaves room for narrative above and inspection below.
    desiredTarget.y = -4;
  }
  document.querySelector('.concept').textContent = frame.illustratedEnding ? 'ILLUSTRATED STOP · NOT MODEL CONTROL' : frame.recorded ? 'RECORDED MODEL · SCRIPTED TRAFFIC' : 'CONCEPT SCENE · NOT TRAINED DRIVING';
  const blocker = frame.blocker || BLOCKER;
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
  vehicleA.visible = vehicleB.visible = pedestrian.visible = true;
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
  futureTrack.visible = !frame.illustratedEnding && ((i >= 3 && i <= 4) || (i === 5 && (frame.recorded || frame.received)));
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
  const phase = clamp((state.time - CHAPTERS[4].start) / (MESSAGE_TIME - CHAPTERS[4].start), 0, 1);
  packet.position.copy(packetCurve.getPoint(phase));
  $('label-message').hidden = !sending;
  $('pedestrian-state').textContent = frame.illustratedEnding ? 'illustrated crossing' : frame.visibleA ? 'visible to A' : frame.received ? (frame.recorded ? 'forecast updated' : 'known from B') : 'hidden from A';
  $('timeline').value = state.time;
  $('time').textContent = formatTime(state.time);
  for (const [car, braking] of [[vehicleA, frame.brakingA], [vehicleB, frame.brakingB], [van, frame.brakingVan]]) {
    car.userData.brakeLamps.forEach(lamp => { lamp.material.emissiveIntensity = braking ? 2.5 : .08; lamp.material.color.set(braking ? 0xff3020 : 0x681f20); });
    if (car.userData.brakeGlow) car.userData.brakeGlow.intensity = braking ? 5 : 0;
  }
  applyVehicleInspection(frame);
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
  if (state.inspection) { inspectVehicle(null); return; }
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
  if (state.inspection) inspectVehicle(null);
  state.explore = !state.explore; state.playing = false; state.dirty = true;
  controls.enabled = state.explore; controls.enableDamping = !reducedMotion && state.explore;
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
  if (event.code === 'Escape' && state.inspection) { event.preventDefault(); inspectVehicle(null); return; }
  if (event.target.closest('button, input, select, summary, a, textarea') || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.code === 'Space') { event.preventDefault(); $('play').click(); }
  if (event.code === 'ArrowRight' || event.code === 'ArrowLeft') { event.preventDefault(); seek(state.time + (event.code === 'ArrowRight' ? 1 : -1), true); }
  if (event.code === 'Home') { event.preventDefault(); $('restart').click(); }
  if (event.code === 'KeyC') $('communication').click();
});
$('label-a').addEventListener('click', () => inspectVehicle('a'));
$('label-b').addEventListener('click', () => inspectVehicle('b'));
$('return-view').addEventListener('click', () => inspectVehicle(null));
const picker = new THREE.Raycaster(), pointer = new THREE.Vector2();
let pointerStart = null;
renderer.domElement.addEventListener('pointerdown', event => { if (event.button === 0) pointerStart = [event.clientX, event.clientY]; });
renderer.domElement.addEventListener('pointercancel', () => { pointerStart = null; });
renderer.domElement.addEventListener('pointerup', event => {
  if (!pointerStart || event.button !== 0) return;
  const distance = Math.hypot(event.clientX - pointerStart[0], event.clientY - pointerStart[1]);
  pointerStart = null;
  if (distance > 6) return; // Orbit drags are not vehicle clicks.
  const bounds = renderer.domElement.getBoundingClientRect();
  pointer.set((event.clientX - bounds.left) / bounds.width * 2 - 1, -(event.clientY - bounds.top) / bounds.height * 2 + 1);
  picker.setFromCamera(pointer, camera);
  const hit = picker.intersectObjects([vehicleA, vehicleB, van].filter(car => car.visible), true)[0];
  if (!hit) return;
  let car = hit.object;
  while (car.parent && car !== vehicleA && car !== vehicleB) car = car.parent;
  if (car === vehicleA || car === vehicleB) inspectVehicle(car === vehicleA ? 'a' : 'b');
});
renderer.domElement.addEventListener('webglcontextlost', event => {
  event.preventDefault(); state.playing = false; updatePlayback();
  document.querySelectorAll('button, input').forEach(control => { control.disabled = true; });
  $('error').hidden = false; $('error-copy').textContent = 'The WebGL context was lost. Reload this page or open the recorded evidence.';
});
resize(); updatePlayback();
let currentFrame = updateFrame();
renderer.setAnimationLoop(now => {
  const elapsed = Math.max(0, (now - state.last) / 1000);
  const dt = Math.min(elapsed, .1); state.last = now;
  if (state.playing) {
    state.time = Math.min(state.time + elapsed, DURATION); state.dirty = true;
    if (state.time >= DURATION) { state.playing = false; updatePlayback(); }
  }
  if (state.dirty) currentFrame = updateFrame();
  if (!state.explore) {
    const alpha = reducedMotion ? 1 : 1 - Math.exp(-dt * 6);
    camera.position.lerp(desiredCamera, alpha);
    controls.target.lerp(desiredTarget, alpha);
  }
  controls.update();
  positionLabel('label-a', currentFrame.a, 2.2);
  positionLabel('label-b', currentFrame.b, 2.2);
  positionLabel('label-pedestrian', currentFrame.pedestrian, 1.7);
  positionLabel('label-shared', sharedPedestrian.position, 1.7);
  positionLabel('label-message', { x: packet.position.x, z: packet.position.z }, packet.position.y + .7);
  renderer.render(scene, camera);
});
$('loading').hidden = true;
