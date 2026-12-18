// Public, consented experiment playback. All neural outputs and example
// Mazed replies were captured before the site was published.
const files = new Map();

async function loadFile(name) {
    if (!files.has(name)) {
        const request = fetch('/replay-data/' + name).then(response => {
            if (!response.ok) throw Error('The saved experiment could not be loaded.');
            return response.json();
        }).catch(error => {
            files.delete(name);
            throw error;
        });
        files.set(name, request);
    }
    return files.get(name);
}

async function decision(trial) {
    const manifest = await loadFile('manifest.json');
    if (!manifest.trials.includes(Number(trial))) throw Error('Select one of the recorded scenes.');
    return loadFile('trial-' + Number(trial) + '.json');
}

export async function replayRequest(url, options = {}) {
    const target = new URL(url, location.origin);
    const method = options.method || 'GET';
    const body = method === 'POST' && typeof options.body === 'string' ? JSON.parse(options.body) : {};
    if (method === 'GET' && target.pathname === '/status') {
        const manifest = await loadFile('manifest.json');
        return {...manifest, ready:true, missing:['Hosted replay'], failure:null, phase:'idle'};
    }
    if (method === 'GET' && target.pathname === '/window' && target.searchParams.get('mode') === 'replay') {
        return (await decision(target.searchParams.get('trial'))).window;
    }
    if (method === 'POST' && target.pathname === '/decide' && body.mode === 'replay') {
        const data = await decision(body.trial);
        return {...data, turn:String(body.trial)};
    }
    if (method === 'POST' && target.pathname === '/voice' && body.cached === true) {
        const data = await decision(body.turn);
        const voices = await loadFile('voices.json');
        const response = voices[data.action];
        if (!response) throw Error('Saved reply unavailable.');
        return response;
    }
    throw Error('This public replay uses the 11 published EEG scenes. Open the local app for new recordings.');
}
