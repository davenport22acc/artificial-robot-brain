import * as THREE from 'three';
import { GLTFLoader } from './GLTFLoader.js';

const canvas = document.getElementById('brainModel');
const phase = document.getElementById('modelPhase');
const time = document.getElementById('modelTime');
const progress = document.getElementById('modelProgress');
const replay = document.getElementById('modelReplay');
const metric = document.getElementById('modelMetrics');
const groups = [
    { key: 'body', start: 0, end: 40 },
    { key: 'social', start: 40, end: 80 },
    { key: 'affect', start: 80, end: 140 },
    { key: 'regulation', start: 140, end: 170 },
    { key: 'memory', start: 170, end: 220 },
    { key: 'modulation', start: 220, end: 240 },
    { key: 'action', start: 240, end: 300 },
];
const motion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const count = 300;
const duration = 700;
const windowMs = 25;
const replayMs = 5100;
const cells = Array(count).fill(null);
const bases = Array(count).fill(null);
const scene = new THREE.Scene();
const camera = new THREE.OrthographicCamera(-2, 2, 1.6, -1.6, 0.1, 50);
camera.position.set(3.2, 5.2, 7.2);
camera.lookAt(0, 0, 0);
const pivot = new THREE.Group();
scene.add(pivot);
scene.add(new THREE.HemisphereLight(0xe1f3df, 0x314b39, 2.5));

function light(color, strength, x, y, z) {
    const lamp = new THREE.DirectionalLight(color, strength);
    lamp.position.set(x, y, z);
    scene.add(lamp);
}
light(0xe4f1d8, 3.2, 4, 5, 6);
light(0x9ccdaf, 2.0, -5, 0, -4);
light(0xcbe5cc, 2.2, -3, 5, -2);

let renderer;
let glows;
let bins = [];
let totals = new Float32Array(count);
let decision = null;
let began = null;
let previousBin = -1;
let ready = false;
let dragging = false;
let priorX = 0;
let priorY = 0;

function resize() {
    const width = Math.max(1, canvas.clientWidth);
    const height = Math.max(1, canvas.clientHeight);
    const aspect = width / height;
    const halfHeight = Math.max(1.62, 1.78 / aspect);
    camera.left = -halfHeight * aspect;
    camera.right = halfHeight * aspect;
    camera.top = halfHeight;
    camera.bottom = -halfHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
}

function makeGlows() {
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const active = new Float32Array(count);
    const geometry = new THREE.BufferGeometry();
    cells.forEach((cell, index) => {
        const point = cell.getWorldPosition(new THREE.Vector3());
        pivot.worldToLocal(point);
        positions.set(point.toArray(), index * 3);
        colors.set(bases[index].clone().lerp(new THREE.Color(0xe5ffe2), 0.5).toArray(), index * 3);
    });
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('tint', new THREE.BufferAttribute(colors, 3));
    geometry.setAttribute('activity', new THREE.BufferAttribute(active, 1).setUsage(THREE.DynamicDrawUsage));
    const shader = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        depthTest: false,
        blending: THREE.AdditiveBlending,
        uniforms: { pixelRatio: { value: renderer.getPixelRatio() } },
        vertexShader: `
            attribute vec3 tint;
            attribute float activity;
            varying vec3 vTint;
            varying float vActivity;
            uniform float pixelRatio;
            void main() {
                vTint = tint;
                vActivity = activity;
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
                gl_PointSize = (8.0 + 26.0 * activity) * pixelRatio;
            }
        `,
        fragmentShader: `
            varying vec3 vTint;
            varying float vActivity;
            void main() {
                float radius = length(gl_PointCoord - 0.5) * 2.0;
                float glow = exp(-radius * radius * 9.0) * (1.0 - smoothstep(0.7, 1.0, radius));
                gl_FragColor = vec4(vTint, glow * vActivity * 0.9);
            }
        `,
    });
    glows = new THREE.Points(geometry, shader);
    glows.renderOrder = 20;
    pivot.add(glows);
}

function setActivity(values, elapsed, complete = false) {
    if (!ready) return;
    const glow = glows.geometry.getAttribute('activity');
    const white = new THREE.Color(0xf1ffed);
    cells.forEach((cell, index) => {
        const intensity = Math.min(1, values[index] / (complete ? 30 : 3));
        cell.material.color.copy(bases[index]).lerp(white, intensity * 0.8);
        cell.material.emissive.copy(bases[index]).lerp(white, intensity * 0.75);
        cell.material.emissiveIntensity = 0.12 + intensity * 2.8;
        glow.setX(index, intensity);
    });
    glow.needsUpdate = true;
    for (const group of groups) {
        let spikes = 0;
        for (let i = group.start; i < group.end; i++) spikes += values[i];
        const rate = spikes * 1000 / ((group.end - group.start) * elapsed);
        const row = document.querySelector('[data-population="' + group.key + '"]');
        row.querySelector('b').textContent = decision ? rate.toFixed(1) + ' Hz' : '–';
        row.querySelector('i').style.width = Math.min(100, rate / 70 * 100) + '%';
    }
}

function startPlayback() {
    if (!decision || !ready) return;
    began = performance.now();
    previousBin = -1;
    progress.value = 0;
    if (motion) finishPlayback();
}

function finishPlayback() {
    began = null;
    phase.textContent = 'Simulation complete';
    time.textContent = '700 / 700 ms';
    progress.value = 700;
    setActivity(totals, duration, true);
    window.dispatchEvent(new CustomEvent('brain-playback-finished'));
}

function applyDecision(value) {
    decision = value;
    began = null;
    previousBin = -1;
    totals = new Float32Array(count);
    bins = Array.from({ length: Math.ceil(duration / windowMs) }, () => new Float32Array(count));
    replay.disabled = !value || !ready;
    if (!value) {
        phase.textContent = ready ? 'Awaiting EEG' : 'Loading 3D brain…';
        time.textContent = '0 / 700 ms';
        progress.value = 0;
        metric.textContent = 'Mean mediator release — · ATP cost —';
        setActivity(totals, duration);
        return;
    }
    for (const [ms, neuron] of value.spikes) {
        if (ms < 0 || ms >= duration || neuron < 0 || neuron >= count) continue;
        bins[Math.floor(ms / windowMs)][neuron]++;
        totals[neuron]++;
    }
    metric.textContent = 'Mean mediator release ' + value.release.toFixed(4)
        + ' · ATP cost ' + value.atp.toFixed(4) + ' mM';
    startPlayback();
}

function frame(now) {
    requestAnimationFrame(frame);
    if (!ready || !renderer || document.hidden) return;
    if (!dragging && !motion && canvas.closest('.step').classList.contains('active')) pivot.rotation.y += 0.0014;
    if (began !== null) {
        const elapsed = Math.min(duration, (now - began) * duration / replayMs);
        if (elapsed >= duration) {
            finishPlayback();
        } else {
            const bin = Math.floor(elapsed / windowMs);
            if (bin !== previousBin) {
                previousBin = bin;
                setActivity(bins[bin], windowMs);
            }
            phase.textContent = elapsed < 300 ? 'EEG sensory drive' : 'Action selection';
            time.textContent = Math.floor(elapsed) + ' / 700 ms';
            progress.value = elapsed;
        }
    }
    renderer.render(scene, camera);
}

async function initialize() {
    try {
        renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        renderer.setClearColor(0x000000, 0);
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.2;
        const gltf = await new GLTFLoader().loadAsync('/brain3d/robot-brain.glb');
        pivot.add(gltf.scene);
        gltf.scene.traverse(obj => {
            if (!obj.isMesh) return;
            if (obj.name.startsWith('cortex_')) {
                obj.material = obj.material.clone();
                obj.material.color.set(0x8caa91);
                obj.material.metalness = 0.12;
                obj.material.transparent = true;
                obj.material.opacity = 0.28;
                obj.material.depthWrite = false;
                obj.renderOrder = 10;
            }
            if (/^(gyri_|dendrites|excitatory_synapses|inhibitory_synapses)/.test(obj.name)) {
                obj.material = obj.material.clone();
                obj.material.color.set(obj.name.startsWith('gyri_') ? 0x65836c : 0x526c58);
                obj.material.emissive.set(0x000000);
                obj.material.metalness = 0.24;
                obj.material.transparent = true;
                obj.material.opacity = obj.name.startsWith('gyri_') ? 0.62 : 0.44;
                obj.material.depthWrite = false;
            }
            const match = /^cell_(\d{3})$/.exec(obj.name);
            if (!match) return;
            const i = Number(match[1]);
            obj.material = obj.material.clone();
            obj.material.metalness = 0.18;
            const tones = [0x9ba78f, 0xa2c8a9, 0xaed1b4, 0x8fa792, 0x8ca9a2, 0xe2dfb6, 0xc3debd];
            obj.material.color.set(tones[groups.findIndex(group => i >= group.start && i < group.end)]);
            bases[i] = obj.material.color.clone();
            cells[i] = obj;
        });
        if (cells.some(cell => !cell)) throw Error('Missing indexed neurons');
        pivot.updateMatrixWorld(true);
        makeGlows();
        new ResizeObserver(resize).observe(canvas);
        resize();
        ready = true;
        window.brainViewReady = true;
        applyDecision(window.brainDecision || null);
        requestAnimationFrame(frame);
    } catch (error) {
        console.error('3D brain unavailable', error);
        phase.textContent = '3D model unavailable';
        document.getElementById('modelFallback').hidden = false;
    }
}

canvas.addEventListener('pointerdown', event => {
    dragging = true;
    priorX = event.clientX;
    priorY = event.clientY;
    canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener('pointermove', event => {
    if (!dragging) return;
    pivot.rotation.y += (event.clientX - priorX) * 0.008;
    pivot.rotation.x = THREE.MathUtils.clamp(pivot.rotation.x + (event.clientY - priorY) * 0.006, -0.75, 0.75);
    priorX = event.clientX;
    priorY = event.clientY;
});
for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(event, () => { dragging = false; });
}
canvas.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'ArrowLeft') pivot.rotation.y -= 0.15;
    if (event.key === 'ArrowRight') pivot.rotation.y += 0.15;
    if (event.key === 'ArrowUp') pivot.rotation.x = Math.min(0.75, pivot.rotation.x + 0.12);
    if (event.key === 'ArrowDown') pivot.rotation.x = Math.max(-0.75, pivot.rotation.x - 0.12);
});
replay.addEventListener('click', startPlayback);
window.addEventListener('brain-decision', event => applyDecision(event.detail));
window.addEventListener('brain-processing', () => { phase.textContent = 'Encoding EEG…'; });
initialize();
