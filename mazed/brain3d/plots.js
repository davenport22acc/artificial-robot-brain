// Coordinates and stroke widths use CSS pixels, independent of display density.
const teal = '#125c50';
const coral = '#c34a39';
const slate = '#536562';
const mint = '#54a895';
const duration = 700;
const cells = 300;
// Mirror eeg.adapter.BANKS. Every fifth neuron is inhibitory and outside both banks.
const rasterColors = Array.from({ length: cells }, (_, cell) => {
    if (cell >= 80 && cell < 140 && cell % 5 !== 4) return cell < 110 ? teal : coral;
    return mint;
});

function prepare(canvas) {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return null;

    const density = Math.min(3, window.devicePixelRatio || 1);
    const pixelsWide = Math.round(width * density);
    const pixelsHigh = Math.round(height * density);
    if (canvas.width !== pixelsWide) canvas.width = pixelsWide;
    if (canvas.height !== pixelsHigh) canvas.height = pixelsHigh;

    const ctx = canvas.getContext('2d');
    ctx.setTransform(pixelsWide / width, 0, 0, pixelsHigh / height, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = '11px "Segoe UI", sans-serif';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    return { ctx, width, height };
}

function label(ctx, text, x, y, align = 'left', color = slate) {
    ctx.textAlign = align;
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
}

function timeLabels(plot, left, ticks, unit) {
    const { ctx, width, height } = plot;
    const end = ticks[ticks.length - 1];
    for (const tick of ticks) {
        const x = left + (width - left - 1) * tick / end;
        if (tick === end) label(ctx, tick + ' ' + unit, x, height - 8, 'right');
        else label(ctx, String(tick), x, height - 8, tick === 0 ? 'left' : 'center');
    }
}

export function drawSignal(canvas, windowData) {
    const plot = prepare(canvas);
    if (!plot || !windowData?.traces?.length) return;
    const { ctx, width, height } = plot;
    const { sites, traces, rail } = windowData;
    const left = 34;
    const spacing = (height - 23) / traces.length;
    const excluded = i => sites[i] === 'Fp1' || rail[i];
    // Keep a common scale across the visible 1–40 Hz traces, without clipping peaks.
    let peak = 0;
    for (let i = 0; i < traces.length; i++) {
        if (excluded(i)) continue;
        for (const value of traces[i]) peak = Math.max(peak, Math.abs(value));
    }
    const scale = Math.max(5, 5 * Math.ceil(peak / 5));
    timeLabels(plot, left, [0, 2, 4, 6, 8], 's');
    traces.forEach((trace, i) => {
        const center = spacing * (i + 0.5);
        label(ctx, sites[i], 1, center);
        if (excluded(i)) {
            label(ctx, rail[i] ? 'Near rail · excluded' : 'Excluded', left, center);
            if (i === 0 && peak) label(ctx, '±' + scale + ' µV', width - 1, center, 'right');
            return;
        }
        ctx.strokeStyle = teal;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        trace.forEach((value, j) => {
            const x = left + (width - left - 1) * j / trace.length;
            const y = center - 0.48 * spacing * value / scale;
            if (j === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.stroke();
    });
}

function simulationTime(plot, left) {
    const ticks = plot.width < 380 ? [0, 150, 300, 500, 700] : [0, 100, 200, 300, 400, 500, 600, 700];
    timeLabels(plot, left, ticks, 'ms');
}

export function drawRaster(canvas, decision, ms = duration) {
    const plot = prepare(canvas);
    if (!plot || !decision?.spikes) return;
    const { ctx, width, height } = plot;
    const left = 40;
    const step = (height - 32) / cells;
    const y = neuron => 7 + (neuron + 0.5) * step;
    simulationTime(plot, left);
    for (const cell of [1, 100, 200, 300]) label(ctx, '#' + cell, 1, y(cell - 1));
    for (const [time, neuron] of decision.spikes) {
        if (time >= ms) break; // np.argwhere emits spikes in chronological order.
        const x = left + (width - left - 2) * time / duration;
        ctx.fillStyle = rasterColors[neuron];
        ctx.fillRect(x, y(neuron) - 0.65, 1.35, 1.3);
    }
}

export function drawAffect(canvas, decision, ms = duration) {
    const plot = prepare(canvas);
    const affect = decision?.affect;
    if (!plot || !affect?.mean) return;
    const { ctx, width, height } = plot;
    const { calm_hz: calm, distress_hz: distress } = affect.mean;
    const left = 43;
    const span = width - left - 3;
    const top = 8;
    const bottom = height - 25;
    // Fix both axes for the entire replay, including quiet bins after the stimulus.
    const peak = Math.max(1, ...calm, ...distress);
    const tick = Math.ceil(peak / 20) * 5;
    const y = hz => bottom - (bottom - top) * hz / (tick * 4);
    simulationTime(plot, left);
    for (let i = 0; i <= 4; i++) {
        const hz = tick * i;
        label(ctx, String(hz) + (i === 4 ? ' Hz' : ''), 1, y(hz));
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, 0, span * Math.max(0, Math.min(1, ms / duration)), height);
    ctx.clip();
    // Each observation summarizes one bin. Connect the bin centers without smoothing.
    function curve(values, color, lineWidth) {
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.beginPath();
        values.forEach((hz, index) => {
            const x = left + span * (index + 0.5) * affect.bin_ms / duration;
            if (index === 0) ctx.moveTo(x, y(hz));
            else ctx.lineTo(x, y(hz));
        });
        ctx.stroke();
    }
    curve(calm, teal, 3);
    curve(distress, coral, 1.7);
    ctx.restore();
}

// The mediator is sampled at the beginning of each bin, including the instant
// of release. Label its own scale so a small response cannot be mistaken for 1.
export function drawMediator(canvas, decision, ms = duration) {
    const plot = prepare(canvas);
    if (!plot || !decision?.affect) return;
    const { ctx, width, height } = plot;
    const { mean, bin_ms, cue_ms } = decision.affect;
    const peak = Math.max(...mean.mediator);
    const span = width - 58, base = height - 23;
    const x = t => 54 + t / duration * span;
    const y = value => base - (base - 9) * value / (peak || 1);
    label(ctx, '0', 0, base);
    if (peak) label(ctx, peak.toFixed(5), 0, 9);
    timeLabels(plot, 54, [0, cue_ms, duration], 'ms');
    const end = Math.min(ms, duration - bin_ms);
    ctx.beginPath();
    ctx.moveTo(x(0), base);
    mean.mediator.forEach((value, i) => {
        const time = i * bin_ms;
        if (time > end) return;
        if (time === cue_ms) ctx.lineTo(x(time), base);
        ctx.lineTo(x(time), y(value));
    });
    ctx.strokeStyle = peak ? coral : slate;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.lineTo(x(Math.floor(end / bin_ms) * bin_ms), base);
    const shade = ctx.createLinearGradient(0, 0, 0, base);
    shade.addColorStop(0, '#d24d3680');
    shade.addColorStop(1, '#d24d3608');
    ctx.fillStyle = shade;
    ctx.fill();
}
