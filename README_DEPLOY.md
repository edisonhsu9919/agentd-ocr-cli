# Deploy Guide — agentd-ocr-cli

How to install, upgrade, smoke-test, and roll back the OCR CLI service on a server. Layout follows the same `releases/{version}` + `current` symlink + `shared/` pattern AgentD uses for other CLI services.

---

## Server layout

```
/opt/agentd-services/ocr-cli/
  releases/
    0.2.0/                      # this release (sources + .venv + .env -> shared)
    0.1.x/                      # prior release(s)
  current -> releases/0.2.0     # active release
  shared/
    service.env                 # real config — never delete on upgrade
    work/                       # OCR working artifacts (manifest.json, blocks/, ...)
    cache/                      # model / inference caches
```

Persistent state lives in `shared/`. `releases/` is replaceable.

---

## Fresh install

```bash
sudo mkdir -p /opt/agentd-services/ocr-cli
sudo chown -R "$USER" /opt/agentd-services/ocr-cli

git clone https://github.com/edisonhsu9919/agentd-ocr-cli.git /tmp/ocr-cli-source
cd /tmp/ocr-cli-source
git checkout v0.2.0

bash scripts/install.sh 0.2.0
# -> creates /opt/agentd-services/ocr-cli/releases/0.2.0
# -> creates .venv + installs requirements
# -> seeds shared/service.env from config/service.env.example
# -> links current -> releases/0.2.0
```

Then edit the real config:

```bash
nano /opt/agentd-services/ocr-cli/shared/service.env
# at minimum set OCR_VLM_API_BASE / OCR_VLM_MODEL
```

Smoke:

```bash
bash /opt/agentd-services/ocr-cli/current/scripts/smoke_test.sh
# OCR_SMOKE_INPUT=/path/to/sample.pdf bash .../smoke_test.sh   # exercises to-markdown
```

Wire into AgentD:

```bash
# merge entry from agentd/cli_registry.example.json into the host AgentD's
# agentd/cli_registry.json — keep the entrypoint as
#   /opt/agentd-services/ocr-cli/current/bin/ocr-cli

sudo systemctl restart agentd-api agentd-worker
```

Verify in AgentD logs:

```
[startup] CLI services: ocr-cli (enabled, isolated, detached-capable)
```

---

## Upgrade

```bash
git -C /tmp/ocr-cli-source fetch --tags
git -C /tmp/ocr-cli-source checkout v0.2.0

bash /tmp/ocr-cli-source/scripts/install.sh 0.2.0
bash /tmp/ocr-cli-source/scripts/upgrade.sh 0.2.0   # switches the symlink

bash /opt/agentd-services/ocr-cli/current/scripts/smoke_test.sh

sudo systemctl restart agentd-api agentd-worker
```

`shared/service.env`, `shared/work/`, and `shared/cache/` survive across upgrades.

---

## Rollback

```bash
bash /opt/agentd-services/ocr-cli/current/scripts/upgrade.sh 0.1.x   # any previously-installed release
sudo systemctl restart agentd-api agentd-worker
```

If `0.1.x` was line-managed before this repo existed (i.e. installed by ad-hoc copy), you may need to re-create it under `releases/0.1.x` from a previous deploy archive before flipping the symlink.

---

## What NOT to put in this repo

- Real `service.env`
- Model weights (`*.pt`, `*.safetensors`, `*.onnx`, PaddleOCR-VL downloads)
- `work/`, `output*/`, `tmp/`, `cache/`
- Production VLM endpoint URLs / API keys
- Real customer documents

`.gitignore` already excludes these patterns. Double-check `git status` before any push.

---

## Migration from prior ad-hoc deployments

If your server currently runs an OCR CLI that was deployed by manual file copy (no version tracking, no `releases/` layout), do this once:

```bash
# 1. snapshot the existing deploy as releases/0.1.x for rollback
mkdir -p /opt/agentd-services/ocr-cli/releases/0.1.x
cp -R /opt/agentd-current-ocr-deploy/. /opt/agentd-services/ocr-cli/releases/0.1.x/

# 2. install v0.2.0 alongside it
bash /tmp/ocr-cli-source/scripts/install.sh 0.2.0

# 3. flip current and restart
bash /opt/agentd-services/ocr-cli/releases/0.2.0/scripts/upgrade.sh 0.2.0
sudo systemctl restart agentd-api agentd-worker

# 4. update AgentD cli_registry.json entrypoint to:
#      /opt/agentd-services/ocr-cli/current/bin/ocr-cli
#    and remove any source-tree-internal paths.
```

After this point, future upgrades follow the standard `install.sh` + `upgrade.sh` flow.

---

## Service env reference

See [`config/service.env.example`](config/service.env.example) for the canonical, commented set of environment variables.
