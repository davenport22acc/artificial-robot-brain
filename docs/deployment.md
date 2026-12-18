# Deploy the robot brain

The same static build supplies the white experiment interface to both Vercel and Fly. The public interface uses the 11 published EEG scenes, real saved UBM and circuit results, and three generic saved Mazed replies. The experiment is labeled as a recorded replay. The full local app supports fresh EEG input and inference.

## Vercel

Use the existing project connected to this repository. Set the production branch to `main`, root directory to the repository root, framework preset to Other, build command to `node deploy/build_vercel.mjs`, and output directory to `public`. No package install is required. These settings are also committed in `vercel.json`.

The shared-brain dashboard still uses the existing server-side environment variables `BRAIN_ORIGIN=https://artificial-robot-brain.fly.dev` and `BRAIN_TOKEN` (the same value as the Fly secret). Never place the token in browser JavaScript.

Redeploy the latest commit from the existing project, or run `vercel --prod` from the linked project checkout.

## Fly.io

Keep the existing app, volume, and secrets. From the repository root on an authenticated Fly CLI:

```sh
git pull --ff-only origin main
fly deploy --remote-only -a artificial-robot-brain
```

The Dockerfile builds the public assets in a Node stage and serves them from the Python brain service. The existing `/health`, `/state`, `/layout`, `/activity`, `/observe` and `/outcome` routes continue to work. A separate local Sophie worker uses the same service.

## Verify the deployment

- [Vercel root](https://artificial-robot-brain.vercel.app/) should show the white EEG experiment and the **Replay** button.
- [Fly health](https://artificial-robot-brain.fly.dev/health) should return `{"ok":true}`.
- [Vercel health](https://artificial-robot-brain.vercel.app/health) should return the same response through the Fly proxy.
- [Live dashboard](https://artificial-robot-brain.vercel.app/legacy/) remains available for the live shared-brain service.

If the older dashboard still appears at the root, check which Git SHA was deployed and that the Vercel root directory and output directory use the values above.

## Reproduce the replay assets locally

With the trained public emotion checkpoints and pinned UBM Tiny weights installed, run `python -m experiments.export_web_replay` to generate an export in the ignored `data/web-replay-generated` directory. That command reads only the released dataset. The committed replay manifest records input and per-file SHA-256 digests, seeds and aggregate results. The three stored Sophie responses are previously generated audio for the three generic action instructions.

Run `node deploy/build_vercel.mjs` to verify the replay files and compile the public directory. The generated directory is ignored by Git.
