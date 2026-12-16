"""Move a built corpus to and from a private Hugging Face dataset repository.

``push`` uploads a build; ``pull`` downloads one onto a machine that cannot or
should not rebuild it — the only transfer channel the project uses, so no
artifact ever moves between machines directly.
"""

import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from xivlore import card


class NotPrivateError(RuntimeError):
    pass


def push(out_dir: Path, repo_id: str) -> str:
    """Upload ``out_dir`` to ``repo_id``, creating it private if needed.

    Refuses to upload to a repository that is not private: the corpus is
    Square Enix copyright and is not licensed for public redistribution.
    """
    manifest = json.loads((out_dir / "manifest.json").read_text())
    # Re-render so the card's load_dataset() snippet names the real repository.
    (out_dir / "README.md").write_text(card.render(manifest, repo_id))

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", visibility="private", exist_ok=True)
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise NotPrivateError(
            f"{repo_id} is public; make it private on Hugging Face before pushing"
        )

    source = manifest["source"]
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=out_dir,
        commit_message=(
            f"Build from ffxiv-datamining {source['commit'][:8]}"
            f" (game {source['game_version'] or 'unknown'})"
        ),
        # Drop data files a previous build wrote but this one did not.
        delete_patterns=["*.parquet"],
    )
    return commit.commit_url


def pull(out_dir: Path, repo_id: str) -> dict:
    """Download ``repo_id`` into ``out_dir``; return the build's manifest.

    The counterpart of ``push`` for a machine that pulls the corpus instead of
    rebuilding it (``xivlore index`` works on the result either way).
    """
    snapshot_download(repo_id, repo_type="dataset", local_dir=out_dir)
    return json.loads((out_dir / "manifest.json").read_text())
