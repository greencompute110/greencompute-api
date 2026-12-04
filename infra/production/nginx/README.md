# nginx on the validator host

Beyond the per-site files (api/control/validator, `model-addresses/`):

- `/etc/nginx/conf.d/gc-gzip-json.conf` — this directory's `gc-gzip-json.conf`:
  gzip the API's JSON (SSE streams stay uncompressed).
- `/etc/nginx/nginx.conf`, in the `http` block: `server_names_hash_bucket_size 128;`
  (room for the long model-address host names). It must be in nginx.conf
  itself, not conf.d: certbot's nginx plugin adds its own copy to nginx.conf's
  `http` block unless one is there already, and a second copy in conf.d makes
  its reload fail ("directive is duplicate"), and certificate renewals fail
  with it. The gateway's TLS watch (application/tls_watch.py) alerts 14 days
  before any of the certificates expires.
- `/etc/nginx/nginx.conf`: `worker_processes 16;` and `worker_rlimit_nofile 8192;`
  instead of `worker_processes auto;`. On a many-core host `auto` starts one
  worker per core, and reloads can fail with "Too many open files" while old and
  new workers overlap (the model-address certificate job reloads nginx).

Always `nginx -t` before `systemctl reload nginx`.
