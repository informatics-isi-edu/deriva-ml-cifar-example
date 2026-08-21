# Local Catalog with deriva-docker

Running this example requires a Deriva catalog. If you don't have access to a
Deriva server, [deriva-docker](https://github.com/informatics-isi-edu/deriva-docker)
stands one up locally. Your hostname becomes `localhost`.

!!! warning "deriva-docker needs patches to build"
    The stack pins each DERIVA component to a git ref at image-build time, and
    several of those refs are stale. Apply the patches in
    [Required patches](#required-patches) before building, or the build fails at
    checkout and authentication fails afterwards.

## Prerequisites

Docker v20+ and Docker Compose v2.15+. On Ubuntu (including WSL2):

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io \
    docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker $USER
exec newgrp docker            # or log out and back in
docker run --rm hello-world   # verify
```

## 1. Clone and generate the environment

```bash
git clone https://github.com/informatics-isi-edu/deriva-docker.git
cd deriva-docker
./utils/generate-env.sh --env test
```

`--env test` writes `~/.deriva-docker/env/localhost.env` and automatically
enables Keycloak and Jupyter. It also generates secrets under
`~/.deriva-docker/env/secrets/localhost/test/`.

## Required patches

Apply all three before building.

**a. Component refs** — `deriva/web/lib/etc/isrd-recipe-conf.d/10_stack_mgmt_checkout.sh`,
in the `DEFAULT_REF` map:

```python
[webauthn]="origin/master"      # was origin/session_resource_arg (deleted)
[hatrac]="origin/master"        # was origin/S3-signature-version-fix (deleted)
[deriva-web]="origin/master"    # was origin/package-namespace-refactor (deleted)
[credenza]="origin/main"        # was origin/m2m_support (predates the RFC 8628 endpoint)
```

**b. Apache configuration** — `deriva/web/entrypoint.sh`, immediately before the
final `exec apache2ctl -D FOREGROUND`. These must sit *outside* the deployment
marker guards so they run on every container start:

```bash
# webauthn2 installs a "WSGIScriptAlias /authn" identical to credenza's and wins,
# so credenza's endpoints 404. These confs are real files, not a2enconf symlinks.
if [ -f /etc/apache2/conf-enabled/wsgi_webauthn2.conf ]; then
  mv /etc/apache2/conf-enabled/wsgi_webauthn2.conf /etc/apache2/conf-available/
fi

# Upstream ships two conflicting WSGISocketPrefix values; the directive is
# server-scoped so the last conf loaded wins. Pin the working one.
cat > /etc/apache2/conf-enabled/zzz-wsgi-socket-prefix.conf <<'EOF'
WSGISocketPrefix /var/run/apache2/wsgi
EOF

# credenza's install substitutes @PYLIBDIR@=/usr/lib/python3/dist-packages, but
# pip installs to /usr/local/lib/python3.<N>/dist-packages.
_credenza_wsgi="$(ls /usr/local/lib/python3*/dist-packages/credenza/credenza_wsgi.py \
                     /usr/lib/python3*/dist-packages/credenza/credenza_wsgi.py 2>/dev/null | head -1)"
if [ -n "${_credenza_wsgi}" ] && [ -f /etc/apache2/conf-enabled/wsgi_credenza.conf ]; then
  sed -i -E "s|(WSGIScriptAlias /authn )[^ ]+|\1${_credenza_wsgi}|" \
    /etc/apache2/conf-enabled/wsgi_credenza.conf
fi
```

**c. Client registry** — no `client_registry.json` ships, so credenza's registry
loads empty and rejects every client with `401 unauthorized_client`. Append to
`deriva/web/lib/home/credenza/config/credenza.env`:

```bash
CREDENZA_ALLOW_UNREGISTERED_CLIENTS=true
```

## 2. Build and start

```bash
cd deriva
docker compose --env-file ~/.deriva-docker/env/localhost.env up -d
```

The first build pulls and compiles everything; budget 20–30 minutes. It brings up
~16 containers: Apache, PostgreSQL, RabbitMQ, Traefik, Keycloak, JupyterHub,
rsyslog, and a Grafana/Prometheus/Loki monitoring set.

## 3. Trust the development CA

```bash
sudo cp deriva/certs/deriva-dev-ca.crt /usr/local/share/ca-certificates/
sudo update-ca-certificates
```

## 4. Verify

```bash
curl -sS -o /dev/null -w '%{http_code}\n' https://localhost/   # 200, no -k needed
curl -sS -X POST https://localhost/authn/device_authorization -d 'client_id=deriva-py'
# expect JSON containing device_code, user_code, verification_uri
```

## 5. Authenticate

This stack uses Keycloak behind Credenza, **not** Globus, so use the Credenza
client:

```bash
uv run deriva-credenza-auth-utils --host localhost login --refresh
```

Device flow: open the printed URL, enter the code, and sign in with a seeded test
account. `--refresh` auto-renews tokens, which matters during long uploads. The
command requires a real TTY.

| Account | Password | Use |
|---|---|---|
| `deriva-admin` | `deriva-admin` | catalog creation |
| `deriva` | `deriva` | ordinary user |

Confirm with `uv run deriva-credenza-auth-utils --host localhost --pretty get-session`
(global options must precede the subcommand).

You can now continue with the [Quick Start](quick-start.md), passing
`--hostname localhost`.

## Managing the stack

```bash
cd deriva-docker/deriva
E="--env-file $HOME/.deriva-docker/env/localhost.env"
docker compose $E ps
docker compose $E stop            # stop, keep data
docker compose $E logs -f web-rproxy
docker compose $E down -v         # destroys all data, including your catalog
```

`down -v` deletes every volume. Catalog IDs, dataset RIDs, and credentials are
all invalidated, so you must re-authenticate, reload data, and re-wire configs.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `permission denied … docker.sock` | Shell predates the `docker` group — `exec newgrp docker` |
| Build fails at `git checkout` | Stale component refs — patch (a) |
| All `/authn/*` return 404 | credenza's `WSGIScriptAlias` path — patch (b) |
| Whole stack returns 500/503 | `WSGISocketPrefix` conflict — patch (b) |
| `401 unauthorized_client` on login | Empty client registry — patch (c) |
| Rebuild has no effect | The `home` volume seeds only when empty, so the entrypoint reinstalls stale sources over your new image. Requires `down -v` |
| `InsecureRequestWarning` flood | Python's `requests` doesn't use the system CA store. Cosmetic locally; filter with `grep -vE 'InsecureRequestWarning\|warnings\.warn'` |


