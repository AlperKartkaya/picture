# Vendored browser dependencies

These files keep the static vehicle story offline and build-tool free. The
browser makes no CDN, telemetry, texture, icon, model, or environment-map
request at runtime.

## Three.js

Three.js **0.186.1 / r186**, MIT, vendored from official upstream commit
`9b4a2ac29c63ccb43fd51c5661f2f873ac2c39b8`:
`build/three.module.js`, `build/three.core.js`,
`examples/jsm/controls/OrbitControls.js`,
`examples/jsm/environments/RoomEnvironment.js`, and `LICENSE`.

Source: https://github.com/mrdoob/three.js/tree/9b4a2ac29c63ccb43fd51c5661f2f873ac2c39b8

`RoomEnvironment` is filtered once through Three.js's PMREM generator for a
fixed studio reflection on PBR materials. It is not a live reflection or an
environment-sensing feature.

## Lucide

`lucide/sprite.svg` contains only the line icons used by this demo. The full
Lucide ISC notice and inherited Feather MIT notice are preserved in
`lucide/LICENSE`.

Source: https://github.com/lucide-icons/lucide/tree/5a92b9ba262de5bf10e864219883267672c05db8

Pinned commit: `5a92b9ba262de5bf10e864219883267672c05db8`. The subset is
assembled directly from upstream `icons/*.svg` into SVG symbols; no npm runtime
or icon-loading package is included.

Vehicle, tree, pedestrian, and building geometry is original procedural project
code.
