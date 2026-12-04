# Baxter Connect v0.6.1 integration validation

Validated on 4 December 2026 in this workspace.

## Integration

- Copied the supplied portable distribution's `app/` into the repository root,
  including the full RobotSim assets, unified Studio, settings gateway,
  networking tools, emulator sources, tests and Compose configuration.
- Preserved original RobotSim archives and their checksums, the original root
  README in `docs/`, and the imported portable folder.
- Added root status/log helpers and checksum-verified portable image loading
  through `./install.sh --portable /path/to/package`.
- Retained the supplied Compose project/image names (`baxter-connect-v060`)
  and configured loopback ports 8081 (Studio), 8001 (API), 5551 (UDP).

## Results

| Check | Result |
|---|---|
| Portable images and image-list SHA-256 checksums | Passed |
| Connectivity/profile unit tests | 8 passed |
| RobotSim regression tests in supplied simulator image | 931 passed, 1 warning |
| Studio TypeScript check and Vite production build | Passed |
| Compose configuration validation | Passed |
| Root launcher shell syntax | Passed |
| Python source AST syntax | Passed |
| Live direct simulator health endpoint, port 8001 | HTTP 200 |
| Live Studio page, port 8081 | HTTP 200 |
| Simulator health through Studio proxy | HTTP 200 |
| Profiles endpoint through Studio proxy | HTTP 200 |
| Robot listing | HTTP 200; Baxter present |

The test warning concerns Starlette's deprecated use of the httpx test-client
integration. Vite reports a JavaScript bundle larger than 500 kB; compilation
succeeds. Browser interaction, physical hardware, optional host networking,
the optional ROS emulator, and Rerun were not exercised.

The three default services were left running after validation. Use
`./stop.sh` from the repository root to stop this stack.

## Git clone and source installation validation

The upload candidate was copied into a temporary Git repository and cloned
locally, preserving the candidate's executable modes and ignoring the portable
folder, `.env`, Python environments, generated builds and node_modules. This
did not create a commit in the actual project repository.

- Fresh clone contains all application source and robot assets; no Git LFS
  pointers, absolute symlinks or files exceeding GitHub's 100 MiB limit were
  present. The upload candidate is approximately 208 MiB, including the
  existing original distribution archives.
- Fresh clone configuration validation and all 8 connectivity tests passed
  without the local `.env` or extracted portable distribution.
- The Compose launcher created `.env` from the tracked `.env.example`.
- All three application images built successfully from source, without
  depending on the portable image archive.
- The freshly source-built simulator passed all 931 regression tests (one
  test-client deprecation warning); Studio TypeScript and Vite build passed
  (the existing bundle-size warning remains).
- A fresh-clone stack with new named volumes started on isolated ports 18081,
  18001 and 15551. Dashboard, profile gateway and proxied simulator health
  returned HTTP 200; the direct simulator API listed Baxter.
- Every root, scripts and Rerun shell launcher passed `bash -n`.
- The repository-local Rerun installer installed its pinned dependencies into
  a new `tools/rerun/.venv`. Its launcher recorded from the isolated simulator,
  loading all 62 geometries without tracebacks. Python 3.12+ is required.
- GitHub Actions checks were added for connectivity tests, shell syntax,
  Compose configuration and frontend compilation. Hosted CI has not yet run.

The current README covers first clone, pulling updates, local configuration,
optional emulator startup, and installing/running Rerun from within the repo.
The temporary clone-validation containers and volumes were removed afterwards;
the main application stack was left running. Changes have not been committed
or pushed to the actual project remote by this validation workflow.


## Integrated emulator default startup patch

The emulator is now in the default Compose deployment. Healthy ROS master,
virtual robot and bridge dependencies gate the gateway and Studio startup.
The bridge readiness endpoint checks its backend connections independently of
lab feedback publication. The launcher verifies emulator status and lab APIs.
The dashboard describes automatic startup, and transient gateway errors give
recovery instructions instead of exposing Docker DNS exceptions.

Validation: a new isolated default deployment started all six services without
profiles or an emulator flag. The dashboard reported connected feedback at
20 Hz. Disabling feedback deliberately reported disconnected, and restoring
lab configuration recovered feedback. Studio TypeScript and Vite build passed.
All 11 root tests passed, including default-stack readiness and DNS error
handling regression tests. This patch does not connect the ROS emulator to
MuJoCo or activate physical robot motion.
