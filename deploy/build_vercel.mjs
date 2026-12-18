import { createHash } from 'node:crypto';
import { existsSync, lstatSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const output = resolve(process.argv[2] ?? join(root, 'public'));
const files = new Map();

function read(source) {
    const path = join(root, source);
    if (!lstatSync(path).isFile()) throw new Error(`Not a regular source file: ${source}`);
    return readFileSync(path);
}

function copy(source, destination = source) {
    files.set(destination, read(source));
}

const localStage = read('mazed/stage.html').toString('utf8');
const localMode = '<meta name="stage-mode" content="local">';
if (!localStage.includes(localMode)) throw new Error('Missing local stage mode marker.');
files.set('index.html', localStage.replace(localMode, '<meta name="stage-mode" content="hosted">'));

for (const entry of readdirSync(join(root, 'mazed/brain3d'), { withFileTypes: true })) {
    if (entry.isFile() && /\.(?:css|js|glb|png|woff2)$|-LICENSE\.txt$/.test(entry.name)) {
        copy(`mazed/brain3d/${entry.name}`, `brain3d/${entry.name}`);
    }
}

copy('mazed/robot-fusion.png', 'robot-fusion.png');
copy('web/index.html', 'legacy/index.html');
for (const name of ['demo.html', 'emotion.html', 'emotion-results.json']) {
    copy(`web/${name}`, name);
}

const manifestSource = 'web/replay-data/manifest.json';
const manifestBytes = read(manifestSource);
const manifest = JSON.parse(manifestBytes);
if (manifest.format !== 1 || !Array.isArray(manifest.trials) || !manifest.trials.length ||
    manifest.trials.some(trial => !Number.isSafeInteger(trial) || trial < 1) ||
    new Set(manifest.trials).size !== manifest.trials.length) {
    throw new Error('Invalid public replay manifest. Run experiments.export_web_replay first.');
}
files.set('replay-data/manifest.json', manifestBytes);

for (const [name, hashKey] of [
    ['recording.txt', 'released EEG'],
    ['events.jsonl', 'released ratings and markers'],
]) {
    const source = `datasets/cyton-screened/${name}`;
    const data = read(source);
    if (manifest.input_sha256?.[hashKey] !== createHash('sha256').update(data).digest('hex')) {
        throw new Error(`Published dataset checksum mismatch: ${name}`);
    }
    files.set(source, data);
}
copy('datasets/cyton-screened/README.md');

function copyReplay(name) {
    const bytes = read(`web/replay-data/${name}`);
    const digest = createHash('sha256').update(bytes).digest('hex');
    if (manifest.output_sha256?.[name] !== digest) {
        throw new Error(`Replay checksum mismatch: ${name}`);
    }
    files.set(`replay-data/${name}`, bytes);
    return JSON.parse(bytes);
}

for (const trial of manifest.trials) {
    copyReplay(`trial-${trial}.json`);
}

if (existsSync(join(root, 'web/replay-data/voices.json'))) {
    const voices = copyReplay('voices.json');
    const actions = ['listen', 'offer_help', 'recharge'];
    if (Object.keys(voices).sort().join(',') !== actions.join(',')) {
        throw new Error('Saved voice file must contain the three generic action replies.');
    }
    for (const action of actions) {
        const reply = voices[action];
        if (Object.keys(reply).sort().join(',') !== 'provider,text,wav' ||
            reply.provider !== 'Saved Mazed Percept-1' ||
            typeof reply.text !== 'string' || !reply.text.trim() ||
            typeof reply.wav !== 'string') {
            throw new Error(`Invalid saved reply: ${action}`);
        }
        const audio = Buffer.from(reply.wav, 'base64');
        if (audio.length < 44 || audio.toString('base64') !== reply.wav ||
            audio.toString('ascii', 0, 4) !== 'RIFF' || audio.toString('ascii', 8, 12) !== 'WAVE') {
            throw new Error(`Invalid saved WAV: ${action}`);
        }
    }
}

// Repeated builds may overwrite their own files. Refuse unknown files or links in
// the output directory so an old or unrelated artifact cannot become public.
function verifyExisting(destination) {
    if (!lstatSync(destination).isDirectory()) throw new Error(`Output must be a directory: ${destination}`);
    for (const entry of readdirSync(destination, { withFileTypes: true })) {
        const path = join(destination, entry.name);
        if (entry.isDirectory()) verifyExisting(path);
        else if (!entry.isFile() || !files.has(relative(output, path).replaceAll('\\', '/'))) {
            throw new Error(`Unexpected file in static output: ${relative(output, path)}`);
        }
    }
}

if (existsSync(output)) verifyExisting(output);
for (const [name, contents] of files) {
    const path = join(output, name);
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, contents);
}
console.log(`Built ${files.size} public files at ${output}.`);
