import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  Play,
  Pause,
  RotateCcw,
  Scissors,
  Sliders,
  Sparkles,
  Eye,
  AlertTriangle,
  CheckCircle2,
} from 'lucide-react';

const MODEL_META = {
  gated_elem: {
    label: 'Gated Attn (Elem)',
    short: 'Gated Elem',
    colorHex: '#10b981',
    colorThree: 0x10b981,
    badge: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  },
  gated_head: {
    label: 'Gated Attn (Head)',
    short: 'Gated Head',
    colorHex: '#38bdf8',
    colorThree: 0x38bdf8,
    badge: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  },
  qknorm: {
    label: 'Standard + QK-Norm',
    short: 'QK-Norm',
    colorHex: '#f59e0b',
    colorThree: 0xf59e0b,
    badge: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  },
  standard: {
    label: 'Standard MHA',
    short: 'Standard MHA',
    colorHex: '#f43f5e',
    colorThree: 0xf43f5e,
    badge: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  },
};

const FACTOR_COLORS = {
  Yaw: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
  'SO(3) Rot': 'bg-sky-500/20 text-sky-300 border-sky-500/40',
  Translation: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
  'Object ID': 'bg-purple-500/20 text-purple-300 border-purple-500/40',
};

const OBJ_NAMES = [
  'Beacon',
  'Monolith',
  'Pyramid',
  'Torus',
  'Octahedron',
  'Prism',
  'Sphere',
  'Cylinder',
];

function createCameraFrustum(color, opacity = 1.0, scale = 0.42) {
  const group = new THREE.Group();
  const w = 0.72 * scale;
  const h = 0.48 * scale;
  const d = 1.05 * scale;

  const apex = new THREE.Vector3(0, 0, 0);
  const tl = new THREE.Vector3(-w, h, -d);
  const tr = new THREE.Vector3(w, h, -d);
  const br = new THREE.Vector3(w, -h, -d);
  const bl = new THREE.Vector3(-w, -h, -d);

  const pts = [
    apex, tl, apex, tr, apex, br, apex, bl,
    tl, tr, tr, br, br, bl, bl, tl,
  ];
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({
    color,
    transparent: opacity < 1.0,
    opacity,
  });
  const lines = new THREE.LineSegments(geo, mat);
  group.add(lines);

  // Small solid body cube at camera optical center
  const bodyGeo = new THREE.BoxGeometry(0.14 * scale, 0.12 * scale, 0.16 * scale);
  const bodyMat = new THREE.MeshStandardMaterial({
    color,
    emissive: color,
    emissiveIntensity: opacity < 1.0 ? 0.15 : 0.55,
    transparent: opacity < 1.0,
    opacity: opacity * 0.85,
    roughness: 0.3,
    metalness: 0.5,
  });
  const body = new THREE.Mesh(bodyGeo, bodyMat);
  group.add(body);

  // Up indicator triangle on top of frustum
  const upPts = [
    new THREE.Vector3(-0.22 * w, h * 1.08, -d),
    new THREE.Vector3(0.22 * w, h * 1.08, -d),
    new THREE.Vector3(0, h * 1.45, -d),
    new THREE.Vector3(-0.22 * w, h * 1.08, -d),
  ];
  const upGeo = new THREE.BufferGeometry().setFromPoints(upPts);
  const upLine = new THREE.Line(upGeo, mat);
  group.add(upLine);

  return group;
}

function createLandmarkMesh(objClass, pos) {
  const group = new THREE.Group();
  let geo;
  switch (objClass % 5) {
    case 0:
      geo = new THREE.OctahedronGeometry(0.32, 0);
      break;
    case 1:
      geo = new THREE.BoxGeometry(0.36, 0.54, 0.36);
      break;
    case 2:
      geo = new THREE.ConeGeometry(0.32, 0.56, 4);
      break;
    case 3:
      geo = new THREE.TorusGeometry(0.26, 0.09, 14, 28);
      break;
    default:
      geo = new THREE.IcosahedronGeometry(0.3, 0);
      break;
  }
  const mat = new THREE.MeshStandardMaterial({
    color: 0xfbbf24,
    emissive: 0xd97706,
    emissiveIntensity: 0.45,
    roughness: 0.25,
    metalness: 0.6,
  });
  const mesh = new THREE.Mesh(geo, mat);
  group.add(mesh);

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0xfef3c7,
    wireframe: true,
    transparent: true,
    opacity: 0.32,
  });
  const wire = new THREE.Mesh(geo.clone(), wireMat);
  wire.scale.setScalar(1.18);
  group.add(wire);

  // Vertical drop line to y = 0 grid
  const dropGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, -pos[1], 0),
  ]);
  const dropMat = new THREE.LineDashedMaterial({
    color: 0xf59e0b,
    dashSize: 0.12,
    gapSize: 0.08,
    transparent: true,
    opacity: 0.45,
  });
  const dropLine = new THREE.Line(dropGeo, dropMat);
  dropLine.computeLineDistances();
  group.add(dropLine);

  group.position.set(pos[0], pos[1], pos[2]);
  return { group, mesh, wire };
}

function applyRotMatrix(obj, mat3) {
  const m4 = new THREE.Matrix4();
  m4.set(
    mat3[0][0], mat3[0][1], mat3[0][2], 0,
    mat3[1][0], mat3[1][1], mat3[1][2], 0,
    mat3[2][0], mat3[2][1], mat3[2][2], 0,
    0, 0, 0, 1
  );
  obj.quaternion.setFromRotationMatrix(m4);
}

function makeCurveTube(pointsArr, color, radius = 0.032, opacity = 0.95) {
  const vecs = pointsArr.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
  if (vecs.length < 2) return null;
  const curve = new THREE.CatmullRomCurve3(vecs, false, 'catmullrom', 0.25);
  const geo = new THREE.TubeGeometry(curve, Math.max(24, vecs.length * 10), radius, 8, false);
  const mat = new THREE.MeshStandardMaterial({
    color,
    emissive: color,
    emissiveIntensity: 0.35,
    transparent: opacity < 1.0,
    opacity,
    roughness: 0.3,
    metalness: 0.2,
  });
  return new THREE.Mesh(geo, mat);
}

function makeDashedTrajectory(pointsArr, color, opacity = 0.65) {
  const vecs = pointsArr.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
  const geo = new THREE.BufferGeometry().setFromPoints(vecs);
  const mat = new THREE.LineDashedMaterial({
    color,
    dashSize: 0.16,
    gapSize: 0.1,
    transparent: true,
    opacity,
  });
  const line = new THREE.Line(geo, mat);
  line.computeLineDistances();
  return line;
}

export default function OVCircuitTelescope({ telescopeData }) {
  const scenes = telescopeData?.scenes || [];
  const [sceneIdx, setSceneIdx] = useState(0);
  const [modelKey, setModelKey] = useState('gated_elem');
  const [surgeryMode, setSurgeryMode] = useState('topk_patch'); // baseline | ablate | invert | patch | topk_patch | topk_ablate
  const [selectedHeadIdx, setSelectedHeadIdx] = useState(0);
  const [topK, setTopK] = useState(2);
  const [stepProgress, setStepProgress] = useState(1.0); // 0..1 continuous playback
  const [isPlaying, setIsPlaying] = useState(true);

  const mountRef = useRef(null);
  const sceneStateRef = useRef({
    renderer: null,
    scene: null,
    camera: null,
    controls: null,
    dynamicGroup: null,
    activeFrustum: null,
    ghostFrustum: null,
    sightLine: null,
    landmarkObj: null,
  });

  const activeScene = scenes[sceneIdx] || scenes[0];
  const modelData = activeScene?.models?.[modelKey];
  const topHeads = modelData?.top_heads || [];
  const selectedHead = topHeads[selectedHeadIdx] || topHeads[0];

  // Determine active trajectory from real PyTorch forward-pass outputs
  const activeTraj = useMemo(() => {
    if (!modelData) return null;
    if (surgeryMode === 'baseline') return modelData.baseline;
    if (surgeryMode === 'topk_patch') return modelData.topk_yaw_patch?.[String(topK)] || modelData.baseline;
    if (surgeryMode === 'topk_ablate') return modelData.topk_yaw_ablate?.[String(topK)] || modelData.baseline;
    if (surgeryMode === 'topk_invert') return modelData.topk_yaw_invert?.[String(topK)] || modelData.baseline;
    if (!selectedHead) return modelData.baseline;
    if (surgeryMode === 'ablate') return selectedHead.ablate;
    if (surgeryMode === 'invert') return selectedHead.invert;
    if (surgeryMode === 'patch') return selectedHead.patch;
    return modelData.baseline;
  }, [modelData, surgeryMode, selectedHead, topK]);

  const showCounterfactualTarget =
    surgeryMode === 'patch' ||
    surgeryMode === 'topk_patch' ||
    surgeryMode === 'invert' ||
    surgeryMode === 'topk_invert';

  // Keep selectedHeadIdx in bounds
  useEffect(() => {
    if (selectedHeadIdx >= topHeads.length) {
      setSelectedHeadIdx(0);
    }
  }, [topHeads.length, selectedHeadIdx]);

  // Playback loop
  useEffect(() => {
    if (!isPlaying) return;
    let rafId;
    let lastTime = performance.now();
    const tick = (now) => {
      const dt = (now - lastTime) / 1000;
      lastTime = now;
      setStepProgress((prev) => {
        const next = prev + dt * 0.22;
        return next > 1.0 ? 0.0 : next;
      });
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying]);

  // Initialize Three.js renderer once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 500;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x060a14);
    scene.fog = new THREE.FogExp2(0x060a14, 0.048);

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.1, 100);
    camera.position.set(5.6, 4.6, 5.8);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.target.set(0, 0.7, -1.2);
    controls.minDistance = 2.5;
    controls.maxDistance = 18;

    // Lighting
    const ambient = new THREE.AmbientLight(0x94a3b8, 0.85);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight(0xe2e8f0, 1.35);
    keyLight.position.set(6, 10, 6);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65);
    rimLight.position.set(-6, 4, -8);
    scene.add(rimLight);

    // Grid floor & axes
    const grid = new THREE.GridHelper(16, 24, 0x1e293b, 0x0f172a);
    grid.position.y = -0.01;
    scene.add(grid);

    const axes = new THREE.AxesHelper(1.2);
    scene.add(axes);

    const dynamicGroup = new THREE.Group();
    scene.add(dynamicGroup);

    sceneStateRef.current = {
      renderer,
      scene,
      camera,
      controls,
      dynamicGroup,
      activeFrustum: null,
      ghostFrustum: null,
      sightLine: null,
      landmarkObj: null,
    };

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w > 0 && h > 0) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    };
    window.addEventListener('resize', handleResize);

    let animId;
    const renderLoop = () => {
      animId = requestAnimationFrame(renderLoop);
      controls.update();
      if (sceneStateRef.current.landmarkObj) {
        sceneStateRef.current.landmarkObj.mesh.rotation.y += 0.012;
        sceneStateRef.current.landmarkObj.wire.rotation.y -= 0.008;
      }
      renderer.render(scene, camera);
    };
    renderLoop();

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener('resize', handleResize);
      controls.dispose();
      renderer.dispose();
    };
  }, []);

  // Rebuild trajectories whenever scene, model, or surgery mode changes
  useEffect(() => {
    const st = sceneStateRef.current;
    if (!st.dynamicGroup || !activeScene || !activeTraj || !modelData) return;

    const grp = st.dynamicGroup;
    while (grp.children.length > 0) {
      const child = grp.children[0];
      grp.remove(child);
    }

    // 1. Landmark
    const landmark = createLandmarkMesh(activeScene.obj_class, activeScene.obj_pos);
    grp.add(landmark.group);
    st.landmarkObj = landmark;

    // 2. Ground truth original trajectory (slate dashed)
    const gtLine = makeDashedTrajectory(activeScene.gt.positions, 0x94a3b8, 0.55);
    grp.add(gtLine);

    // 3. Counterfactual yaw-inverted GT (violet/cyan dashed) when doing yaw surgery
    if (showCounterfactualTarget && activeScene.cf_gt) {
      const cfLine = makeDashedTrajectory(activeScene.cf_gt.positions, 0xa855f7, 0.85);
      grp.add(cfLine);
      // Small diamond markers on counterfactual target
      const cfMat = new THREE.MeshBasicMaterial({ color: 0xc084fc });
      const cfGeo = new THREE.OctahedronGeometry(0.055, 0);
      activeScene.cf_gt.positions.forEach((p, idx) => {
        if (idx === 0) return;
        const m = new THREE.Mesh(cfGeo, cfMat);
        m.position.set(p[0], p[1], p[2]);
        grp.add(m);
      });
    }

    // 4. Baseline ghost trajectory (when surgery is active)
    if (surgeryMode !== 'baseline') {
      const ghostTube = makeCurveTube(modelData.baseline.positions, 0x475569, 0.016, 0.32);
      if (ghostTube) grp.add(ghostTube);
    }

    // 5. Active model trajectory (luminous tube + step nodes)
    const activeColor = MODEL_META[modelKey].colorThree;
    const activeTube = makeCurveTube(activeTraj.positions, activeColor, 0.036, 0.96);
    if (activeTube) grp.add(activeTube);

    const nodeGeo = new THREE.SphereGeometry(0.062, 12, 12);
    const nodeMat = new THREE.MeshStandardMaterial({
      color: activeColor,
      emissive: activeColor,
      emissiveIntensity: 0.6,
    });
    activeTraj.positions.forEach((p) => {
      const s = new THREE.Mesh(nodeGeo, nodeMat);
      s.position.set(p[0], p[1], p[2]);
      grp.add(s);
    });

    // 6. Camera frustums (active + ghost baseline)
    const activeFrustum = createCameraFrustum(activeColor, 1.0, 0.48);
    grp.add(activeFrustum);
    st.activeFrustum = activeFrustum;

    const ghostFrustum = createCameraFrustum(0x94a3b8, 0.35, 0.44);
    ghostFrustum.visible = surgeryMode !== 'baseline';
    grp.add(ghostFrustum);
    st.ghostFrustum = ghostFrustum;

    // 7. Sightline from active camera to landmark
    const sightGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(...activeScene.obj_pos),
    ]);
    const sightMat = new THREE.LineBasicMaterial({
      color: 0xfbbf24,
      transparent: true,
      opacity: 0.28,
    });
    const sightLine = new THREE.Line(sightGeo, sightMat);
    grp.add(sightLine);
    st.sightLine = sightLine;
  }, [activeScene, activeTraj, modelData, modelKey, surgeryMode, showCounterfactualTarget]);

  // Update camera frustum pose smoothly for current stepProgress
  const seqLen = activeScene?.seq_len || 1;
  const maxStepIdx = Math.max(1, seqLen - 1);
  const floatIdx = stepProgress * maxStepIdx;
  const stepIdx = Math.min(maxStepIdx, Math.round(floatIdx));

  useEffect(() => {
    const st = sceneStateRef.current;
    if (!st.activeFrustum || !activeTraj || !modelData || !activeScene) return;

    const i0 = Math.min(maxStepIdx, Math.floor(floatIdx));
    const i1 = Math.min(maxStepIdx, i0 + 1);
    const alpha = floatIdx - i0;

    // Interpolate position
    const p0 = activeTraj.positions[i0];
    const p1 = activeTraj.positions[i1];
    const pos = [
      p0[0] + (p1[0] - p0[0]) * alpha,
      p0[1] + (p1[1] - p0[1]) * alpha,
      p0[2] + (p1[2] - p0[2]) * alpha,
    ];
    st.activeFrustum.position.set(pos[0], pos[1], pos[2]);
    applyRotMatrix(st.activeFrustum, activeTraj.rot_matrices[stepIdx]);

    // Update ghost frustum
    if (st.ghostFrustum && surgeryMode !== 'baseline') {
      const gp0 = modelData.baseline.positions[i0];
      const gp1 = modelData.baseline.positions[i1];
      st.ghostFrustum.position.set(
        gp0[0] + (gp1[0] - gp0[0]) * alpha,
        gp0[1] + (gp1[1] - gp0[1]) * alpha,
        gp0[2] + (gp1[2] - gp0[2]) * alpha
      );
      applyRotMatrix(st.ghostFrustum, modelData.baseline.rot_matrices[stepIdx]);
    }

    // Update sightline
    if (st.sightLine) {
      const posAttr = st.sightLine.geometry.attributes.position;
      posAttr.setXYZ(0, pos[0], pos[1], pos[2]);
      posAttr.setXYZ(1, activeScene.obj_pos[0], activeScene.obj_pos[1], activeScene.obj_pos[2]);
      posAttr.needsUpdate = true;
    }
  }, [floatIdx, stepIdx, maxStepIdx, activeTraj, modelData, activeScene, surgeryMode]);

  // Live telemetry at current stepIdx
  const telemetry = useMemo(() => {
    if (!activeScene || !activeTraj || !modelData) return null;
    const gtYaw = activeScene.gt.yaw_deg[stepIdx] ?? 0;
    const cfYaw = activeScene.cf_gt.yaw_deg[stepIdx] ?? 0;
    const predYaw = activeTraj.yaw_deg[stepIdx] ?? 0;
    const predObj = activeTraj.obj_pred[stepIdx] ?? 0;
    const objCorrect = predObj === activeScene.obj_class;
    const frameId = activeScene.frames[stepIdx] ?? 0;
    const basePos = modelData.baseline.positions[stepIdx];
    const curPos = activeTraj.positions[stepIdx];
    const drift = Math.hypot(
      curPos[0] - basePos[0],
      curPos[1] - basePos[1],
      curPos[2] - basePos[2]
    );
    return { gtYaw, cfYaw, predYaw, predObj, objCorrect, frameId, drift };
  }, [activeScene, activeTraj, modelData, stepIdx]);

  if (!activeScene || !modelData) {
    return null;
  }

  return (
    <div className="glass-panel glow-emerald rounded-2xl overflow-hidden border border-slate-800/80">
      {/* Top Toolbar: Scene + Model Selector */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-slate-800/80 bg-slate-950/60">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center">
            <Eye className="w-4 h-4 text-emerald-400" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-white tracking-tight">
              Interactive 3D OV-Circuit Telescope
            </h3>
            <p className="text-[11px] text-slate-400">
              100% real PyTorch forward-pass trajectories · Drag to orbit, scroll to zoom
            </p>
          </div>
        </div>

        {/* Architecture Toggle */}
        <div className="flex flex-wrap items-center gap-1.5">
          {['standard', 'qknorm', 'gated_head', 'gated_elem'].map((k) => {
            const active = modelKey === k;
            const meta = MODEL_META[k];
            return (
              <button
                key={k}
                onClick={() => setModelKey(k)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all border ${
                  active
                    ? meta.badge + ' shadow-sm'
                    : 'bg-slate-900/70 text-slate-400 border-slate-800 hover:text-slate-200 hover:border-slate-700'
                }`}
              >
                <span
                  className="inline-block w-2 h-2 rounded-full mr-1.5"
                  style={{ backgroundColor: meta.colorHex }}
                />
                {meta.short}
              </button>
            );
          })}
        </div>
      </div>

      {/* Main Grid: 3D Viewport + Surgery Control Deck */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        {/* Left: 3D Viewport (7 cols) */}
        <div className="lg:col-span-7 relative flex flex-col border-b lg:border-b-0 lg:border-r border-slate-800/80">
          {/* Scene Tabs */}
          <div className="flex flex-wrap items-center gap-1.5 px-4 py-2.5 bg-slate-950/40 border-b border-slate-800/60">
            {scenes.map((sc, idx) => (
              <button
                key={sc.id}
                onClick={() => setSceneIdx(idx)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                  idx === sceneIdx
                    ? 'bg-slate-800 text-white border border-slate-700'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/60'
                }`}
              >
                {sc.name}
              </button>
            ))}
          </div>

          {/* WebGL Canvas */}
          <div className="relative h-[430px] sm:h-[490px] w-full bg-[#060a14]">
            <div ref={mountRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

            {/* Top-left HUD: Live Telemetry */}
            {telemetry && (
              <div className="absolute top-3 left-3 pointer-events-none space-y-1.5">
                <div className="bg-slate-950/85 backdrop-blur-md border border-slate-800/90 rounded-xl px-3 py-2 text-[11px] font-mono space-y-1">
                  <div className="flex items-center justify-between gap-4">
                    <span className="text-slate-400">STEP</span>
                    <span className="text-white font-semibold">
                      t = {stepIdx} / {maxStepIdx}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-4">
                    <span className="text-slate-400">FRAME</span>
                    <span
                      className={
                        telemetry.frameId === 0
                          ? 'text-cyan-300 font-semibold'
                          : 'text-amber-300 font-semibold'
                      }
                    >
                      {telemetry.frameId === 0 ? 'EGOCENTRIC' : 'ALLOCENTRIC'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-4">
                    <span className="text-slate-400">YAW (PRED)</span>
                    <span className="text-emerald-300 font-semibold">
                      {telemetry.predYaw.toFixed(1)}°
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-4">
                    <span className="text-slate-400">
                      {showCounterfactualTarget ? 'YAW (FLIP GT)' : 'YAW (ORIG GT)'}
                    </span>
                    <span className="text-purple-300">
                      {(showCounterfactualTarget ? telemetry.cfYaw : telemetry.gtYaw).toFixed(1)}°
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-4">
                    <span className="text-slate-400">POS DRIFT</span>
                    <span className="text-slate-200">{telemetry.drift.toFixed(2)} m</span>
                  </div>
                  <div className="flex items-center justify-between gap-4 pt-0.5 border-t border-slate-800">
                    <span className="text-slate-400">LANDMARK ID</span>
                    <span
                      className={`inline-flex items-center gap-1 font-semibold ${
                        telemetry.objCorrect ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {telemetry.objCorrect ? (
                        <CheckCircle2 className="w-3 h-3" />
                      ) : (
                        <AlertTriangle className="w-3 h-3" />
                      )}
                      {OBJ_NAMES[telemetry.predObj]}
                    </span>
                  </div>
                </div>
              </div>
            )}

            {/* Bottom-left Legend */}
            <div className="absolute bottom-3 left-3 pointer-events-none flex flex-wrap gap-2 bg-slate-950/80 backdrop-blur-md border border-slate-800/80 rounded-lg px-2.5 py-1.5 text-[10px] text-slate-300">
              <span className="flex items-center gap-1.5">
                <span
                  className="w-2.5 h-1 rounded-full"
                  style={{ backgroundColor: MODEL_META[modelKey].colorHex }}
                />
                Model Pred
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-0.5 bg-slate-400" />
                Orig GT
              </span>
              {showCounterfactualTarget && (
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 bg-purple-400" />
                  Yaw-Flip Target
                </span>
              )}
              <span className="flex items-center gap-1.5">
                <span className="w-2 h-2 rotate-45 bg-amber-400 inline-block" />
                {activeScene.obj_name}
              </span>
            </div>
          </div>

          {/* Playback Scrubber Bar */}
          <div className="flex items-center gap-3 px-4 py-3 bg-slate-950/60 border-t border-slate-800/80">
            <button
              onClick={() => setIsPlaying((p) => !p)}
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 transition-colors"
              title={isPlaying ? 'Pause' : 'Play'}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            </button>
            <button
              onClick={() => {
                setIsPlaying(false);
                setStepProgress(0);
              }}
              className="p-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-slate-400 hover:text-slate-200 transition-colors"
              title="Reset to t=0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
            <input
              type="range"
              min={0}
              max={1}
              step={0.005}
              value={stepProgress}
              onChange={(e) => {
                setIsPlaying(false);
                setStepProgress(parseFloat(e.target.value));
              }}
              className="flex-1 accent-emerald-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
            />
            <span className="text-xs font-mono text-slate-400 w-16 text-right">
              t={stepIdx}/{maxStepIdx}
            </span>
          </div>
        </div>

        {/* Right: OV Circuit Surgery Control Deck (5 cols) */}
        <div className="lg:col-span-5 flex flex-col bg-slate-950/35 p-4 space-y-4 max-h-[600px] overflow-y-auto">
          {/* Surgery Mode Selector */}
          <div>
            <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
              <Scissors className="w-3.5 h-3.5 text-emerald-400" />
              Surgical Intervention Mode
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {[
                { id: 'baseline', label: 'Baseline (Intact)' },
                { id: 'topk_patch', label: 'Top-K Yaw Patch' },
                { id: 'ablate', label: '1-Head Ablate (α=0)' },
                { id: 'invert', label: '1-Head Invert (α=-1)' },
                { id: 'patch', label: '1-Head Yaw Patch' },
                { id: 'topk_ablate', label: 'Top-K Yaw Ablate' },
              ].map((m) => (
                <button
                  key={m.id}
                  onClick={() => setSurgeryMode(m.id)}
                  className={`px-2.5 py-2 rounded-lg text-xs font-medium text-left transition-all border ${
                    surgeryMode === m.id
                      ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200'
                      : 'bg-slate-900/70 border-slate-800/90 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {/* Top-K Slider when in Top-K mode */}
          {(surgeryMode === 'topk_patch' || surgeryMode === 'topk_ablate') && (
            <div className="p-3 rounded-xl bg-slate-900/75 border border-slate-800">
              <div className="flex items-center justify-between text-xs mb-2">
                <span className="text-slate-300 font-medium flex items-center gap-1.5">
                  <Sliders className="w-3.5 h-3.5 text-purple-400" />
                  Top-k Yaw Heads Targeted
                </span>
                <span className="font-mono text-purple-300 font-semibold">
                  k = {topK} ({modelData.top_yaw_head_ids.slice(0, topK).join(', ')})
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={4}
                step={1}
                value={topK}
                onChange={(e) => setTopK(parseInt(e.target.value, 10))}
                className="w-full accent-purple-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <p className="text-[11px] text-slate-400 mt-1.5">
                {surgeryMode === 'topk_patch'
                  ? 'Injects counterfactual yaw-inverted OV outputs from only the top-k yaw heads. Watch whether the trajectory snaps cleanly onto the purple yaw-flip target without breaking Landmark ID.'
                  : 'Zero-ablates the top-k yaw heads simultaneously.'}
              </p>
            </div>
          )}

          {/* Top-8 Causally Ranked OV Heads */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-sky-400" />
                Top-8 OV Heads (Causal Rank)
              </span>
              <span className="text-[10px] font-mono text-slate-500">Click head to inspect / edit</span>
            </div>
            <div className="space-y-1.5">
              {topHeads.map((h, idx) => {
                const isSel = idx === selectedHeadIdx;
                const imp = h.norm_impacts;
                const tot = imp.yaw + imp.rot + imp.trans + imp.obj + 1e-6;
                return (
                  <button
                    key={h.head_id}
                    onClick={() => {
                      setSelectedHeadIdx(idx);
                      if (surgeryMode === 'baseline' || surgeryMode.startsWith('topk')) {
                        setSurgeryMode('ablate');
                      }
                    }}
                    className={`w-full p-2.5 rounded-xl border text-left transition-all ${
                      isSel
                        ? 'bg-slate-800/90 border-emerald-500/50 ring-1 ring-emerald-500/20'
                        : 'bg-slate-900/55 border-slate-800/80 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 mb-1.5">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-xs font-bold text-white">
                          {h.head_id}
                        </span>
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-medium border ${
                            FACTOR_COLORS[h.dominant_factor] || 'bg-slate-800 text-slate-300'
                          }`}
                        >
                          {h.dominant_factor}
                        </span>
                      </div>
                      <div className="flex items-center gap-2.5 text-[10px] font-mono text-slate-400">
                        <span>Purity {(h.purity * 100).toFixed(0)}%</span>
                        <span>erank {h.effective_rank.toFixed(1)}</span>
                      </div>
                    </div>
                    {/* 4-factor stacked attribution bar */}
                    <div className="h-1.5 w-full rounded-full bg-slate-950 overflow-hidden flex">
                      <div
                        style={{ width: `${(imp.yaw / tot) * 100}%` }}
                        className="bg-emerald-400"
                        title={`Yaw: ${(imp.yaw * 100).toFixed(1)}%`}
                      />
                      <div
                        style={{ width: `${(imp.rot / tot) * 100}%` }}
                        className="bg-sky-400"
                        title={`SO(3) Rot: ${(imp.rot * 100).toFixed(1)}%`}
                      />
                      <div
                        style={{ width: `${(imp.trans / tot) * 100}%` }}
                        className="bg-amber-400"
                        title={`Translation: ${(imp.trans * 100).toFixed(1)}%`}
                      />
                      <div
                        style={{ width: `${(imp.obj / tot) * 100}%` }}
                        className="bg-purple-400"
                        title={`Object ID: ${(imp.obj * 100).toFixed(1)}%`}
                      />
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Selected Head OV Singular Value Spectrum */}
          {selectedHead && (
            <div className="p-3 rounded-xl bg-slate-900/75 border border-slate-800">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-slate-200 font-mono">
                  {selectedHead.head_id} · W_OV Singular Spectrum
                </span>
                <span className="text-[11px] font-mono text-emerald-300">
                  PR = {selectedHead.participation_ratio.toFixed(2)}
                </span>
              </div>
              <div className="flex items-end gap-1 h-16 pt-2">
                {selectedHead.singular_values.map((sv, i) => (
                  <div
                    key={i}
                    className="flex-1 rounded-t-sm transition-all"
                    style={{
                      height: `${Math.max(4, sv * 100)}%`,
                      backgroundColor: MODEL_META[modelKey].colorHex,
                      opacity: 0.35 + 0.65 * sv,
                    }}
                    title={`σ_${i + 1}/σ_1 = ${sv.toFixed(3)}`}
                  />
                ))}
              </div>
              <div className="flex justify-between text-[10px] font-mono text-slate-500 mt-1">
                <span>σ₁</span>
                <span>σ₈</span>
                <span>σ₁₆</span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
