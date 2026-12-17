# Deployment

The chosen production environment is a local machine with an NVIDIA GPU
(developed and run on a 12 GB RTX 3080 Ti). Everything the service needs —
models, index, corpus — lives on that machine; no cloud account is required.
The service is `xivlore serve` ([ADR 0008](adr/0008-fastapi-with-documented-sampling.md)),
run under systemd so it starts at boot, restarts on failure, and survives
logout.

## Bring-up from a clean machine

1. **Prerequisites**: [uv](https://docs.astral.sh/uv/), and
   [Ollama](https://ollama.com) running as a service with GPU support
   (`sudo pacman -S ollama-cuda` or the installer for your distro, then
   `systemctl enable --now ollama`).

2. **Code and models**:

   ```sh
   git clone git@github.com:kseeman/FFXIV-Lore-Bot && cd FFXIV-Lore-Bot
   ollama pull embeddinggemma
   ollama pull gemma4:12b-it-qat        # or gemma4:e4b-it-qat on tighter VRAM
   ```

3. **Corpus**, one of two equivalent routes:

   ```sh
   uv run xivlore fetch && uv run xivlore build    # rebuild from source (~40 min CPU)
   ```

   or, on a machine that should pull rather than rebuild (needs an HF read
   token for the private dataset):

   ```sh
   uv run hf auth login
   uv run xivlore pull Vauldamir/ffxiv-lore
   ```

4. **Index** (~35 min, GPU):

   ```sh
   uv run xivlore index
   ```

5. **Service**:

   ```sh
   mkdir -p ~/.config/systemd/user
   cp deploy/xivlore.service ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now xivlore
   loginctl enable-linger $USER
   ```

   For an on-demand service instead of an always-on one — a desktop that
   shares its GPU with other work, say — skip the `enable` and `linger`
   lines and switch it with `systemctl --user start xivlore` /
   `... stop xivlore`.

6. **Verify**: `curl -s localhost:8000/health` reports the index size and
   models; `http://localhost:8000` lands on the interactive API docs, where
   every endpoint can be exercised from the browser.

A fine-tuned model (see `train/`) joins the deployment with
`ollama create xivlore-e4b -f <Modelfile>` and
`ExecStart=... xivlore serve --chat-model xivlore-e4b` in the unit.

## Updating

- **New game patch**: `fetch` + `build` + `index`, then
  `systemctl --user restart xivlore`. The `/health` endpoint warns when the
  served index is stale relative to the build.
- **New code**: `git pull`, `uv sync`, restart the service.

## Demoing on a Mac

The same stack runs self-contained on an Apple Silicon Mac (Metal), which
makes a laptop demo independent of the machine at home. With
[Homebrew](https://brew.sh): `brew install uv ollama`, then follow the
bring-up above, using the `pull` route for the corpus and `gemma4:e4b-it-qat`
as the chat model — on 16 GB of unified memory, prefer the E4B models and
leave the 12B alone. A terminal `uv run xivlore serve` is all a demo needs;
skip the systemd step (that's Linux-only).

The fine-tuned model travels the same private-repo channel as the corpus.
The repo holds the current best tune (trained with the refusal mix); earlier
tunes stay in its git history:

```sh
uv run hf download Vauldamir/xivlore-e4b --local-dir xivlore-e4b
ollama create xivlore-e4b -f xivlore-e4b/Modelfile
uv run xivlore serve --chat-model xivlore-e4b
```

## Remote access

The server binds `127.0.0.1` on purpose and has no authentication or rate
limiting of its own — do not expose it to the internet by port-forwarding. To
let chosen people use it from elsewhere, put identity in front and leave the
bind alone:

- **Tailscale** (recommended): join the machine to a tailnet and share access;
  invited devices reach `http://<machine>:8000` with no open router ports.
- **Cloudflare Tunnel + Access**: a public URL gated by an email allowlist;
  the home IP is never exposed and scanning noise never arrives.

Each request costs seconds of GPU time, so anonymous public exposure is a
denial-of-service invitation quite apart from any other concern.

## Other environments

The same five steps run unchanged on any Linux host with an NVIDIA GPU — for
example an internal cloud instance (g5-class on AWS), using the `pull` route
for the corpus so the only outbound dependencies are GitHub, PyPI, Hugging
Face, and the Ollama registry. Keep such an endpoint internal (VPC/VPN);
the Remote access section's reasoning applies even more strongly there.
