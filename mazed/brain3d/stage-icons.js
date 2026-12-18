import * as THREE from 'three';
import { GLTFLoader } from './GLTFLoader.js';

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const views = [];
const crystal = [0x6bb198, 0xc5eee3, 0xf2daae, 0xd7e9be].map(color =>
    new THREE.MeshPhysicalMaterial({
        color, metalness: 0.33, roughness: 0.21, clearcoat: 1, clearcoatRoughness: 0.15,
        transparent: true, opacity: 0.88, depthWrite: false
    })
);

function createView(id, object, scale) {
    const canvas = document.getElementById(id);
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.setClearColor(0, 0);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.3;
    const scene = new THREE.Scene();
    const group = new THREE.Group();
    group.add(object);
    scene.add(group, new THREE.HemisphereLight(0xe4f6df, 0x293d32, 2.8));
    for (const [color, intensity, position] of [
        [0xe8f7e1, 3.5, [3, 5, 6]], [0xa1d2b4, 2.2, [-4, 3, -3]]
    ]) {
        const lamp = new THREE.DirectionalLight(color, intensity);
        lamp.position.set(...position);
        scene.add(lamp);
    }
    const camera = new THREE.OrthographicCamera(-2, 2, 2, -2, 0.1, 50);
    camera.position.set(4.5, 3.4, 6.5);
    camera.lookAt(0, 0, 0);
    function resize() {
        const width = Math.max(canvas.clientWidth, 1);
        const height = Math.max(canvas.clientHeight, 1);
        const aspect = width / height;
        const half = Math.max(scale, scale / aspect);
        camera.left = -half * aspect;
        camera.right = half * aspect;
        camera.top = half;
        camera.bottom = -half;
        camera.updateProjectionMatrix();
        renderer.setSize(width, height, false);
        renderer.render(scene, camera);
    }
    new ResizeObserver(resize).observe(canvas);
    resize();
    views.push({ renderer, scene, camera, group, step: canvas.closest('.step') });
}

function encoder() {
    const group = new THREE.Group();
    const geometry = new THREE.SphereGeometry(0.084, 20, 14);
    // Four matched posterior electrode sites, each with sixteen encoder tokens.
    for (let site = 0; site < 4; site++) {
        const orbit = new THREE.Group();
        orbit.rotation.set(0.3 + site * 0.58, site * Math.PI / 4, site * 0.5);
        group.add(orbit);
        for (let index = 0; index < 16; index++) {
            const token = new THREE.Mesh(geometry, crystal[site]);
            const angle = index * Math.PI / 8;
            token.position.set(0.86 * Math.cos(angle), 0.65 * Math.sin(angle), 0);
            orbit.add(token);
        }
    }
    return group;
}

function voiceWave() {
    const group = new THREE.Group();
    const amplitudes = [0.09, 0.23, 0.46, 0.29, 0.76, 1.22, 0.82, 0.34, 0.68, 0.43, 0.12];
    for (const [i, amplitude] of amplitudes.entries()) {
        const geometry = new THREE.CapsuleGeometry(0.058, amplitude, 8, 24);
        const bar = new THREE.Mesh(geometry, crystal[i % 3 === 0 ? 0 : 1]);
        bar.position.set((i - 5) * 0.146, 0, Math.cos(i * 0.6) * 0.12);
        group.add(bar);
    }
    group.rotation.y = 0.62;
    return group;
}

async function initialize() {
    try {
        createView('encoderModel', encoder(), 1.13);
        createView('voiceModel', voiceWave(), 1.0);
        const headset = await new GLTFLoader().loadAsync('/brain3d/eeg-headset.glb');
        createView('headsetModel', headset.scene, 1.65);
    } catch (error) {
        console.error('Timeline 3D asset unavailable', error);
    }
    function frame(now) {
        requestAnimationFrame(frame);
        if (document.hidden || reducedMotion) return;
        for (const view of views) {
            if (!view.step.classList.contains('active')) continue;
            if (view.step.dataset.step === 'voice') {
                view.group.rotation.y = 0.25 * Math.sin(now / 1200);
            } else {
                view.group.rotation.y += 0.003;
            }
            view.renderer.render(view.scene, view.camera);
        }
    }
    requestAnimationFrame(frame);
}
initialize();
