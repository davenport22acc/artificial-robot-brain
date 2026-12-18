# Sophie

A microphone lobby for the artificial robot brain. Starting a call mints a one-hour LiveKit token on the server and dispatches the agent named `robot-brain`. Sophie joins through Mazed Percept-1 when that worker is already registered on the same LiveKit project.

The page runs without credentials and does not place a call until `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET` are set in the environment. On the published app those values come from App Secrets.

```bash
npm install
npm run dev
```
