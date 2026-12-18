# Sophie microphone lobby

Sophie asks for a spoken distress rating from 0 to 10, responds through Mazed Percept-1 and asks for a second rating. The speaker can decline or stop at any point. The worker sends explicit ratings to the adaptive v4 brain service. The [EEG stage](../docs/eeg-stage.md) runs separately.

## Run locally

1. Follow the [v4 voice setup](../docs/mazed-v4.md) from the repository root. Start the brain service at `http://127.0.0.1:8765` and the `python -m mazed.v4 dev` worker. Both need the same brain access settings. Keep [the stage](http://127.0.0.1:8765/demo.html) open to watch the turn.
2. Set `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in the lobby server's environment or its ignored `voice/.env.local`. Next.js runs inside `voice/` and does not load the worker's root file. Use the same LiveKit project for both. Keep Mazed and brain credentials in the worker.
3. In a separate terminal, run these commands from `voice/`.

```bash
npm ci
npm run dev
```

Open [the lobby](http://127.0.0.1:3000). Obtain the speaker's consent before selecting **Start the call**. LiveKit and Mazed receive microphone audio. The server issues a one-hour room token and dispatches the registered `robot-brain` worker. Only local development accepts a simulated viewer. Published calls require a verified Cursor identity outside preview.

Use **one conversation and one worker at a time**. Start a fresh brain for each participant. Leave the stage controls alone during a call. If interrupted, inspect the stage for a pending decision and clear it with **No second report**.

The default worker calls `observe`, then `outcome` or `skip`. The optional `python -m mazed.agent dev` worker uses `again` or `skip` for the same `/outcome` API. Both workers register as `robot-brain`. Port 8743 and `/feedback` belong to the legacy service.
