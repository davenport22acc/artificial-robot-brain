import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Static build requires Node.js"
)
def test_static_build_publishes_only_the_hosted_demo(tmp_path):
    output = tmp_path / "public"
    command = ["node", str(ROOT / "deploy/build_vercel.mjs"), str(output)]
    subprocess.run(command, cwd=ROOT, check=True, timeout=30)

    index = (output / "index.html").read_text(encoding="utf-8")
    assert '<meta name="stage-mode" content="hosted">' in index
    assert 'src="/brain3d/stage-ui.js"' in index
    assert (output / "brain3d/stage-replay.js").is_file()
    for asset in (
        "neuron.png",
        "eeg-headset.glb",
        "robot-brain.glb",
        "robot-brain-lite.glb",
        "stage.css",
    ):
        assert (output / "brain3d" / asset).is_file()
    assert (output / "brain3d/THREE-LICENSE.txt").is_file()
    assert (output / "legacy/index.html").read_bytes() == (
        ROOT / "web/index.html"
    ).read_bytes()
    for file in ("demo.html", "emotion.html", "emotion-results.json"):
        assert (output / file).read_bytes() == (ROOT / "web" / file).read_bytes()

    manifest = json.loads((output / "replay-data/manifest.json").read_bytes())
    expected_replays = {f"trial-{trial}.json" for trial in manifest["trials"]}
    if (output / "replay-data/voices.json").exists():
        expected_replays.add("voices.json")
    assert {file.name for file in (output / "replay-data").iterdir()} == {
        "manifest.json",
        *expected_replays,
    }
    for name in expected_replays:
        path = output / "replay-data" / name
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == manifest["output_sha256"][name]
        )

    assert {file.name for file in output.iterdir()} == {
        "index.html",
        "brain3d",
        "robot-fusion.png",
        "legacy",
        "demo.html",
        "emotion.html",
        "emotion-results.json",
        "replay-data",
        "datasets",
    }
    assert not any(
        file.suffix in {".py", ".blend", ".npz", ".safetensors"}
        for file in output.rglob("*")
    )

    # A generated public directory can be reused, but unknown files cannot be served.
    subprocess.run(command, cwd=ROOT, check=True, timeout=30)
    (output / "unexpected.txt").write_text("not a public artifact", encoding="utf-8")
    dirty_build = subprocess.run(
        command, cwd=ROOT, check=False, capture_output=True, text=True, timeout=30
    )
    assert dirty_build.returncode != 0
    assert "Unexpected file in static output" in dirty_build.stderr
