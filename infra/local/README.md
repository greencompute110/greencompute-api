# Local test stack

The Green Compute API on one machine, for development and testing: gateway,
control plane, validator, builder and one node agent, with Postgres, Redis,
NATS and an image registry. It has no GPUs and takes no payments; see
[What is not real](#what-is-not-real).

## Start

Put the three repositories side by side:

```bash
git clone https://github.com/greencompute110/greencompute.git        # protocol
git clone https://github.com/greencompute110/greencompute-api.git    # this repo
git clone https://github.com/greencompute110/greencompute-node.git   # node agent
```

You need Docker with Compose, and internet access: the containers install
their Python packages each time they are created. From the folder that holds
the three clones:

```bash
docker compose -f greencompute-api/infra/local/docker-compose.yml up -d --wait
```

It returns when everything is healthy (about half a minute once the images
are there). `migrate` and `call-keys` run once and exit with code 0; all other
services stay up:

```bash
docker compose -f greencompute-api/infra/local/docker-compose.yml ps -a
```

## Ports

All ports listen on `127.0.0.1` only. To move one, set its variable before
`up`; to listen on another address, set `GREENCOMPUTE_LOCAL_BIND_ADDRESS`.

| Port | Service | Variable |
| --- | --- | --- |
| 28000 | gateway (the public API; `/docs` lists its routes) | `GREENCOMPUTE_LOCAL_GATEWAY_PORT` |
| 28001 | control plane | `GREENCOMPUTE_LOCAL_CONTROL_PLANE_PORT` |
| 28002 | validator | `GREENCOMPUTE_LOCAL_VALIDATOR_PORT` |
| 28003 | builder | `GREENCOMPUTE_LOCAL_BUILDER_PORT` |
| 28007 | node agent | `GREENCOMPUTE_LOCAL_NODE_AGENT_PORT` |
| 15432 | Postgres (`greencompute` / `greencompute`) | `GREENCOMPUTE_LOCAL_POSTGRES_PORT` |
| 16379 | Redis | `GREENCOMPUTE_LOCAL_REDIS_PORT` |
| 14222 | NATS client | `GREENCOMPUTE_LOCAL_NATS_PORT` |
| 18222 | NATS monitor | `GREENCOMPUTE_LOCAL_NATS_MONITOR_PORT` |
| 15000 | image registry | `GREENCOMPUTE_LOCAL_REGISTRY_PORT` |

Every service answers `/healthz` and `/readyz`.

## Keys

The staff key is `local-staff-key`. Send it as `X-API-Key` or
`Authorization: Bearer`. To use another value, set `GREENCOMPUTE_ADMIN_API_KEY`
before `up`.

That key, the database password and the node agent's
`greencompute-node-local-secret` exist for this stack only. Never use them
anywhere else.

- The gateway and the validator accept the staff key on their staff routes.
- `/_metrics` on every service answers 404 without it and 200 with it.
- The control plane's staff routes accept only staff keys stored in the
  database. Make one through the gateway:

  ```bash
  curl -s -X POST http://127.0.0.1:28000/platform/api-keys \
    -H 'X-API-Key: local-staff-key' -H 'Content-Type: application/json' \
    -d '{"name":"local-staff","admin":true}'
  ```

### A normal account

`POST /platform/register` creates an account and `POST /platform/api-keys`
gives it a key. Both take the staff key here; a key made this way is not a
staff key.

```bash
GW=http://127.0.0.1:28000

curl -s -X POST $GW/platform/register \
  -H 'X-API-Key: local-staff-key' -H 'Content-Type: application/json' \
  -d '{"username":"tester","email":"tester@example.com"}'
# {"user_id":"<user_id>", ...}

curl -s -X POST $GW/platform/api-keys \
  -H 'X-API-Key: local-staff-key' -H 'Content-Type: application/json' \
  -d '{"name":"tester","user_id":"<user_id>"}'
# {"secret":"gk_...","admin":false, ...}
```

Use the `secret` as `Authorization: Bearer gk_...`. Staff routes refuse it
with 403.

An account can also be made with no staff key at all, by signing in with a
wallet: `POST /platform/auth/wallet/challenge`, sign the message, then
`POST /platform/auth/wallet/verify`. A throwaway key pair is enough.

To give an account credit:

```bash
curl -s -X POST $GW/platform/billing/admin/credit \
  -H 'X-API-Key: local-staff-key' -H 'Content-Type: application/json' \
  -d '{"user_id":"<user_id>","amount_usd":20}'
```

## Calls from the gateway to the node agent

The gateway signs every call it makes to a node agent with a pass: good for
one request (method, path, query and body), one machine and one minute, and
accepted once. The node agent holds only the public key and has no shared
secret, so a call to its API without a valid pass gets 401 (only `/healthz`,
`/livez` and `/readyz` stay open).

`call-keys` makes the key pair the first time the stack starts and keeps it
in two Docker volumes: the signing key is mounted into the gateway, the
public key into the node agent. No key is in this repository.

To make a pass by hand, run this in the gateway container:

```bash
docker compose -f greencompute-api/infra/local/docker-compose.yml exec -T gateway sh -c \
  'export GREENCOMPUTE_NODE_CALL_SIGNING_KEY=$(cat /run/call-keys/signing-key); python -' <<'PY'
import urllib.request
from greencompute_gateway.infrastructure.node_calls import call_pass

url = "http://node-agent:8007/agent/v1/gpu-status"
request = urllib.request.Request(url, headers={"X-Agent-Auth": call_pass("GET", url)})
print(urllib.request.urlopen(request).status)  # 200
PY
```

## What is not real

- **GPUs.** The node agent reports two GPUs that do not exist.
- **Pods and VMs.** The node agent runs with stub backends. A pod rental
  reaches `ready` in a few seconds, but no container is started: its SSH
  address is not reachable, and its logs and command output are empty.
- **Models.** A model deployment is scheduled and then fails its health
  check; no model runtime is installed.
- **Chain.** The validator connects to no chain, and the gateway's watchers
  for on-chain payments are off.
- **Payments.** Card top-ups answer 503. Crypto payments are not watched. Use
  the staff credit call above.
- **Builds.** There is no object store and no build executor. A build is
  accepted, its archive is checked, and it then stays at `staging`; nothing
  is built or pushed.
- **Email and alerts.** None are sent; alerts go to the gateway's log.

Wallet screening is real: at start the gateway downloads the public sanctions
lists, and it asks a public on-chain sanctions oracle about each EVM wallet
that signs in.

## Stop and wipe

```bash
# pause; the next `up -d --wait` carries on with the same data and keys
docker compose -f greencompute-api/infra/local/docker-compose.yml stop

# remove everything: containers, database, keys
docker compose -f greencompute-api/infra/local/docker-compose.yml down -v
```
