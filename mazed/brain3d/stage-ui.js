import { drawSignal, drawRaster, drawAffect, drawMediator } from './plots.js';
import { replayRequest } from './stage-replay.js';

const el = id => document.getElementById(id);
const hosted = document.querySelector('meta[name="stage-mode"]')?.content === 'hosted';
document.body.classList.toggle('hosted', hosted);
const put = (id, value) => { el(id).textContent = value; };
const sound = el('audio'), scene = el('scene'), voice = el('output');
const names = { listen: 'Listen', offer_help: 'Offer help', recharge: 'Recharge' };
const controls = ['recorded', 'upload', 'live', 'scene', 'output', 'again'];
const steps = [...document.querySelectorAll('.step')];
let mode = 'replay';
let status, uploaded, preview, result;
let processing = false, inResults = false, checking = false, loadingWindow = false;
let version = 0, elapsed = 0, error = '';

async function api(url, options = {}) {
    if (hosted) return replayRequest(url, options);
    const response = await fetch(url, { ...options, headers: { 'X-Stage': '1', ...options.headers } });
    const data = await response.json();
    if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Could not process this request.');
    return data;
}

function post(url, data) {
    return api(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
}

function activeStep(key) {
    const at = steps.findIndex(step => step.dataset.step === key);
    steps.forEach((step, index) => {
        step.classList.toggle('active', index === at);
        step.classList.toggle('done', index < at);
        if (index === at) step.setAttribute('aria-current', 'step');
        else step.removeAttribute('aria-current');
    });
}

function updateControls() {
    for (const id of controls) el(id).disabled = processing || !status;
    el('upload').disabled = processing || !status || hosted;
    el('live').disabled = processing || !status || hosted;
    const available = status?.ready && preview && !preview.issues.length;
    const voiceOK = voice.value === 'silent' || (voice.value === 'saved' ? status?.saved.length === 3 : !status?.missing.length);
    el('recorded').disabled = processing || !status?.trials.length;
    el('run').disabled = processing || !available || !voiceOK;
    let message = status?.failure || error || preview?.issues.join(' · ') || '';
    if (!message && !status?.ready) message = hosted ? 'Loading the published experiment…' : 'Loading UBM Tiny…';
    if (!message && !voiceOK) message = 'Mazed credentials or saved audio are missing.';
    if (!message && !preview) message = mode === 'live' ? 'Waiting for Cyton…' : 'Checking the recording…';
    el('health').classList.toggle('error', !!(error || status?.failure || preview?.issues.length));
    put('health', message);
    el('modelReplay').disabled = processing || !window.brainViewReady || !result;
}

function selectedWindow() {
    if (mode === 'live') return {mode};
    const params = {mode, trial: Number(scene.value)};
    if (mode === 'upload') params.upload = uploaded.upload;
    return params;
}

async function refreshWindow() {
    if (processing || inResults || loadingWindow || !status) return;
    loadingWindow = true;
    const current = version;
    try {
        const response = await api('/window?' + new URLSearchParams(selectedWindow()));
        if (version !== current) return;
        error = '';
        preview = response;
        put('stepInput', mode === 'live' ? '8 s · Live preview' : '8 channels · 250 Hz');
    } catch (e) {
        if (version === current) {
            error = e.message;
            preview = null;
        }
    } finally {
        loadingWindow = false;
        updateControls();
        if (current !== version) refreshWindow();
    }
}

function choose(source, keepSelection = false) {
    version++;
    mode = source;
    preview = null;
    error = '';
    for (const [button, key] of Object.entries({recorded:'replay', upload:'upload', live:'live'})) {
        el(button).setAttribute('aria-pressed', mode === key);
    }
    el('sceneLabel').hidden = mode === 'live';
    el('liveNote').hidden = mode !== 'live';
    put('stepInput', mode === 'live' ? 'Waiting for Cyton' : '8 channels · 250 Hz');
    put('uploadHint', hosted ? 'Published experiment · Choose a screened scene to replay its recorded neural activity.' : mode === 'live' ? 'Experimental · Start a Cyton TXT recording in OpenBCI GUI. Each decision needs eight new seconds.'
        : 'OpenBCI TXT · Optional events.jsonl · EEG stays on this computer');
    if (mode !== 'live' && !keepSelection) {
        const record = mode === 'upload' ? uploaded : status;
        const marked = mode === 'replay' || record.marked;
        put('sceneType', marked ? 'Recorded scene' : 'EEG window');
        scene.setAttribute('aria-label', marked ? 'Recorded EEG scene' : 'EEG window');
        scene.replaceChildren(...record.trials.map(n => new Option((marked ? 'Scene ' : 'Window ') + n, n)));
        // A release example for this experiment. Keep every screened scene selectable.
        if (marked && record.trials.includes(15)) scene.value = '15';
    }
    activeStep('input');
    if (mode === 'replay' && !status.trials.length) {
        scene.replaceChildren(new Option('No recording', ''));
        error = 'Choose Upload EEG or Live Cyton. No local experiment was configured.';
        updateControls();
        return;
    }
    updateControls();
    refreshWindow();
}

async function checkStatus() {
    if (checking || processing || inResults) return;
    checking = true;
    try {
        const next = await api('/status');
        if (processing || inResults) return;
        const initial = !status;
        status = next;
        voice.options[1].disabled = next.saved.length !== 3;
        voice.options[0].disabled = !!next.missing.length;
        if (initial) {
            if (next.missing.length) voice.value = next.saved.length === 3 ? 'saved' : 'silent';
            const date = next.recordedDate ? new Date(next.recordedDate + 'T12:00:00').toLocaleDateString('en-GB',
                {day:'numeric', month:'short', year:'numeric'}) + ' · ' : '';
            put('dataset', next.trials.length ? date + next.trials.length + ' scenes' : 'No recording');
            choose('replay');
        }
    } catch {
        status = null;
        error = hosted ? 'The published experiment could not be loaded. Retrying…' : 'Local EEG server unavailable. Retrying…';
    } finally {
        checking = false;
        updateControls();
    }
}

async function uploadFiles(files) {
    if (hosted || !files.length || processing || !status) return;
    const raw = files.filter(f => /\.txt$/i.test(f.name));
    const events = files.filter(f => /\.jsonl$/i.test(f.name));
    if (raw.length !== 1 || events.length > 1 || raw.length + events.length !== files.length) {
        error = 'Choose one OpenBCI TXT file and, optionally, its events.jsonl file together.';
        updateControls();
        return;
    }
    const size = events[0]?.size || 0;
    if (raw[0].size > 128 * 1024 ** 2 || size > 1024 ** 2) {
        error = 'Select up to 128 MiB of EEG and 1 MiB of events.';
        updateControls();
        return;
    }
    processing = true;
    version++;
    updateControls();
    put('health', 'Screening the recording on this computer…');
    try {
        uploaded = await api('/upload', {
            method:'POST',
            headers:{'Content-Type':'application/octet-stream', 'X-Events-Bytes':String(size)},
            body:new Blob([...events, raw[0]])
        });
        put('uploadInfo', uploaded.trials.length + (uploaded.marked ? ' scenes' : ' windows') + ' · Replace file');
        processing = false;
        choose('upload');
    } catch (e) {
        processing = false;
        error = e.message;
        updateControls();
    }
}

function draw() {
    if (!el('inputPreview').hidden) drawSignal(el('previewEEG'), preview);
    if (!result || el('results').hidden) return;
    drawSignal(el('eeg'), result.window);
    drawRaster(el('raster'), result, elapsed);
    drawAffect(el('affect'), result, elapsed);
    drawMediator(el('mediator'), result, elapsed);
}

function inspectRun(index) {
    const r = result.affect.runs[index];
    const rating = result.window.ratings?.distress;
    put('exampleTitle', el('selection').textContent + ' · Run ' + (index + 1));
    put('exampleRating', rating == null ? 'No rating for this window.' : 'The participant reported distress of ' + rating + '/10.');
    put('exampleDrive', 'Distress cells averaged ' + r.distress_hz.toFixed(2) + ' Hz and calm cells averaged '
        + r.calm_hz.toFixed(2) + ' Hz. ' + (r.release > 0
        ? 'The ' + r.margin_hz.toFixed(2) + ' Hz difference triggered a release of ' + r.release.toFixed(5) + ' on the model’s 0–1 scale.'
        : 'Distress cells did not fire faster, so there was no release.'));
    put('exampleAction', r.action === r.blocked
        ? 'The action stayed the same with receptors blocked. Both versions chose “' + names[r.action] + '”.'
        : 'With receptors active, this run chose “' + names[r.action] + '”. Blocking the signal changed it to “' + names[r.blocked] + '”.');
    el('example').hidden = false;
    [...el('seeds').children].forEach((item, n) => item.setAttribute('aria-pressed', n === index));
    put('comparison', 'Run ' + (index + 1) + ' · Active — ' + names[r.action] + ' · Blocked — ' + names[r.blocked]);
    put('runRates', 'During input, distress cells fired at ' + r.distress_hz.toFixed(2) + ' Hz and calm cells at '
        + r.calm_hz.toFixed(2) + ' Hz. Release ' + r.release.toFixed(5) + ' · ATP cost ' + r.atp_cost_mM.toFixed(5) + ' mM per cell.');
}

function renderDecision() {
    const d = result;
    const {runs, release_runs} = d.affect;
    const n = runs.length;
    const ratings = d.window.ratings;
    el('inputPreview').hidden = true;
    el('results').hidden = false;
    put('sourceTag', '8 s · 1–40 Hz display');
    put('ratings', ratings ? 'Self-report · Distress ' + ratings.distress + '/10 · Concern ' + ratings.concern
        + '/10 · Help ' + ratings.help + '/10' : 'No self-report for this window.');
    put('release', release_runs ? 'Signal released in ' + release_runs + ' of ' + n + ' runs' : 'No signal released');
    put('cost', 'Mean release ' + d.release.toFixed(5) + ' on a 0–1 scale. Mean ATP cost ' + d.atp.toFixed(5) + ' mM per affect cell.');
    put('effect', 'Blocking the signal changed ' + d.changes + ' of ' + n + ' decisions.');
    put('decision', names[d.action]);
    put('guidance', 'Instruction to Sophie — ' + d.guidance);
    put('votes', 'Votes · ' + Object.entries(names).map(([key, title]) => title + ' ' + (d.votes[key] || 0)).join(' · ')
        + (d.tie ? '. Tie resolved by the first matching vote in fixed seed order.' : '.'));
    el('seeds').replaceChildren(...runs.map((r, i) => {
        const button = document.createElement('button');
        button.textContent = i + 1;
        button.setAttribute('aria-label', 'Run ' + (i + 1) + (r.release ? ', signal released' : ', no release'));
        button.classList.toggle('positive', r.release > 0);
        button.onclick = () => inspectRun(i);
        return button;
    }));
    let chosen = runs.findIndex(run => run.action !== run.blocked);
    if (chosen < 0) chosen = runs.findIndex(run => run.release > 0);
    inspectRun(Math.max(0, chosen));
    elapsed = window.brainViewReady ? 0 : 700;
    draw();
}

function replay() {
    activeStep('brain');
    put('stepBrain', 'Replaying spikes');
    return new Promise(resolve => {
        function finish() {
            window.removeEventListener('brain-playback-finished', finish);
            clearTimeout(timeout);
            elapsed = 700;
            draw();
            put('stepBrain', '700 ms · Run 1');
            resolve();
        }
        const timeout = setTimeout(finish, 6500);
        window.addEventListener('brain-playback-finished', finish);
        window.brainDecision = result;
        window.dispatchEvent(new CustomEvent('brain-decision', {detail:result}));
        el('modelReplay').disabled = true;
        if (!window.brainViewReady) finish();
    });
}

function reset() {
    sound.pause();
    sound.removeAttribute('src');
    sound.load();
    sound.hidden = true;
    result = null;
    inResults = false;
    document.body.classList.remove('showing');
    el('setup').hidden = false;
    for (const id of ['results', 'status', 'running', 'inputPreview', 'example']) el(id).hidden = true;
    window.brainDecision = null;
    window.dispatchEvent(new CustomEvent('brain-decision', {detail:null}));
    put('stepEncoder', 'EEG encoding');
    put('stepBrain', '300 neurons');
    put('stepVoice', 'Mazed voice');
    choose(mode, true);
    window.scrollTo({top:0, behavior:'instant'});
}

async function run() {
    if (processing || el('run').disabled) return;
    version++;
    processing = inResults = true;
    const saved = voice.value === 'saved';
    el('setup').hidden = true;
    el('running').hidden = el('status').hidden = false;
    el('status').classList.remove('error');
    document.body.classList.add('showing');
    window.scrollTo({top:0, behavior:'instant'});
    el('inputPreview').hidden = false;
    put('previewTag', mode === 'live' ? 'Last preview · awaiting capture' : '8 s · 1–40 Hz display');
    draw();
    put('selection', mode === 'live' ? 'Live Cyton' :
        (mode === 'upload' ? 'Uploaded EEG' : 'Experiment dataset') + ' · ' + scene.selectedOptions[0].text);
    put('stepInput', '8 s captured');
    put('stepEncoder', hosted ? 'Saved UBM features' : 'Encoding…');
    put('status', hosted ? 'Loading recorded UBM and neural simulation results…' : 'Encoding eight seconds of EEG with UBM Tiny…');
    activeStep('encoding');
    updateControls();
    const observe = setInterval(async () => {
        try {
            const state = await api('/status');
            if (!processing || result || state.phase !== 'simulating') return;
            activeStep('brain');
            put('stepEncoder', '64 × 192 features');
            put('stepBrain', 'Simulating…');
            put('status', 'Simulating 12 decisions and testing each with the signal blocked…');
        } catch { /* The decision request reports any failure. */ }
    }, 250);
    try {
        result = await post('/decide', selectedWindow());
        clearInterval(observe);
        put('stepEncoder', hosted ? '64 × 192 · saved' : '64 × 192 features');
        put('voiceTag', saved ? 'Saved Mazed audio · Sophie' : 'Mazed · Sophie');
        put('text', 'Waiting for audio…');
        put('status', hosted ? 'Playing back the recorded 700 ms neural simulation.' : 'Replaying 700 ms of simulated activity at reduced speed.');
        renderDecision();
        await replay();
        if (voice.value === 'silent') {
            put('stepVoice', 'Voice off');
            put('voiceTag', 'Selected behavior');
            put('text', 'Simulation only. No voice request sent.');
            el('status').hidden = true;
            return;
        }
        activeStep('voice');
        put('stepVoice', saved ? 'Loading audio' : 'Generating reply');
        put('status', saved ? 'Loading the saved reply for this action…' : 'Sophie is generating a reply through Mazed…');
        const reply = await post('/voice', {turn:result.turn, cached:saved});
        put('voiceTag', reply.provider + ' · Sophie');
        put('text', reply.text || 'Voice response ready.');
        sound.src = 'data:audio/wav;base64,' + reply.wav;
        sound.hidden = false;
        put('stepVoice', 'Reply ready');
        el('status').hidden = true;
        try { if (!video.open) await sound.play(); } catch {
            put('status', 'Press Play below to hear Sophie.');
            el('status').hidden = false;
        }
    } catch (e) {
        put('status', e.message);
        el('status').classList.add('error');
        if (result) {
            put('stepVoice', 'Unavailable');
            put('text', 'No voice reply. The simulation results are still available.');
        } else {
            put('stepEncoder', 'Stopped');
            put('stepBrain', 'No decision');
        }
    } finally {
        clearInterval(observe);
        processing = false;
        updateControls();
    }
}

el('recorded').onclick = () => choose('replay');
el('live').onclick = () => choose('live');
scene.onchange = () => choose(mode, true);
voice.onchange = updateControls;
el('upload').onclick = () => el('files').click();
el('files').onchange = e => {
    uploadFiles([...e.target.files]);
    e.target.value = '';
};
el('sources').ondragover = e => { e.preventDefault(); el('sources').classList.add('dropping'); };
el('sources').ondragleave = () => el('sources').classList.remove('dropping');
el('sources').ondrop = e => {
    e.preventDefault();
    el('sources').classList.remove('dropping');
    uploadFiles([...e.dataTransfer.files]);
};
el('run').onclick = run;
el('again').onclick = reset;
el('modelReplay').addEventListener('click', () => {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    activeStep('brain');
    put('stepBrain', 'Replaying spikes');
    el('modelReplay').disabled = true;
});
window.addEventListener('brain-playback-finished', () => {
    if (!result) return;
    put('stepBrain', '700 ms · Run 1');
    updateControls();
});
window.addEventListener('spike-frame', e => {
    elapsed = e.detail;
    if (!result) return;
    drawRaster(el('raster'), result, elapsed);
    drawAffect(el('affect'), result, elapsed);
    drawMediator(el('mediator'), result, elapsed);
});
window.addEventListener('resize', draw);
sound.onplay = () => {activeStep('voice'); put('stepVoice', 'Speaking');};
sound.onpause = () => {if (inResults) put('stepVoice', 'Paused');};
sound.onended = () => put('stepVoice', 'Reply complete');

const video = el('video');
el('watch').onclick = () => {
    const player = document.createElement('iframe');
    player.title = 'Artificial Robot Brain · YouTube Short';
    player.referrerPolicy = 'strict-origin-when-cross-origin';
    player.allow = 'autoplay; encrypted-media; picture-in-picture; fullscreen';
    player.src = 'https://www.youtube-nocookie.com/embed/q6grxS3aTek?playsinline=1&autoplay=1';
    sound.pause();
    el('player').replaceChildren(player);
    video.showModal();
};
video.onclose = () => el('player').replaceChildren();

if (hosted) {
    put('uploadInfo', 'Local app');
    el('live').querySelector('small').textContent = 'Local app';
    el('upload').title = el('live').title = 'Available in the local app';
    el('run').textContent = 'Replay';
    voice.options[0].disabled = true;
    voice.value = 'saved';
}
updateControls();
checkStatus();
setInterval(() => { if (!document.hidden) checkStatus(); }, 3500);
setInterval(() => { if (mode === 'live' && !document.hidden) refreshWindow(); }, 950);
