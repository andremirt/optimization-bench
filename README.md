<!-- omit in toc -->
# GEMM Optimization Bench

A Dockerized marimo notebook for profiling **GEMM (General Matrix Multiplication)** workloads across multiple implementation strategies and hardware configurations.

- [Features](#features)
- [Notebook execution and development](#notebook-execution-and-development)
- [Image builds and publication](#image-builds-and-publication)
  - [Image targets](#image-targets)
  - [Local Docker build](#local-docker-build)
  - [GitHub Actions](#github-actions)
- [Docker deployment](#docker-deployment)
  - [Image selection](#image-selection)
  - [Development modes](#development-modes)
  - [Local cleanup](#local-cleanup)
- [Kubernetes deployment](#kubernetes-deployment)
  - [Image selection](#image-selection-1)
  - [Initial deployment](#initial-deployment)
  - [Development modes](#development-modes-1)
  - [Notebook access](#notebook-access)
  - [Profiling](#profiling)
  - [Stop the deployment](#stop-the-deployment)
  - [Cleanup](#cleanup)
- [Slurm deployment](#slurm-deployment)
  - [Image selection](#image-selection-2)
  - [Interactive session](#interactive-session)
  - [Development modes](#development-modes-2)
  - [Batch submission and automation](#batch-submission-and-automation)
  - [Notebook access](#notebook-access-1)
- [License](#license)


## Features

- Compare optimization techniques on CPU: 
  - NumPy with OpenBLAS
  - Numba JIT with naive/optimized custom kernels
  - Fortran with OpenBLAS/IntelMKL
  - Fortran with naive/optimized custom kernels with compiler support for gfortran, flang and ifx
  - C++ with naive/optimized custom kernels with compiler support for gcc, clang and icpx
- *GPU support to be added*


> [!WARNING]
> These instructions outline a path towards automated deployments. Proceed with caution when extending them into CI/CD workflows: self-hosted runners with access to Docker hosts, Kubernetes clusters, or HPC systems can expose credentials, data, and compute resources to workflow code. Allowing untrusted code to reach that access poses a severe security risk. Follow site-approved security policies and isolate image builds from deployment access.


## Notebook execution and development

Containerized execution is the recommended approach for kernel development. The [project's images](#image-builds-and-publication) provide the notebook, Python environment, and compiler and library stack needed to explore the full benchmark surface.

The direct commands below introduce the notebook execution and development workflows also used inside containers. Running them directly on the host requires Python 3.15.3, uv 0.14.0, and the native compilers and libraries needed by the selected benchmark implementations.

**Numba, C++ and Fortran kernels:** Use the notebook's interactive controls to configure and launch benchmarks. Run the following from the repository root:

```bash
uv sync
uv run marimo run optimization-bench.py
```

Open [`http://localhost:2718`](http://localhost:2718) to access the notebook.
Press `Ctrl-C` in the terminal to stop the server.

Each benchmark launch starts fresh worker processes. Changed kernel source is compiled on the next launch that uses it, without restarting the notebook server.

**Imported Python modules:** Changes to modules in [`src`](src/) already loaded in the notebook require a server restart or
[module autoreloading](https://docs.marimo.io/guides/editor_features/module_autoreloading/) configured.
Modules used only by benchmark workers are imported afresh on the next benchmark launch.


**Python dependencies:** After changing `pyproject.toml` or `uv.lock`, stop the server, run `uv sync` in the same environment, and restart marimo.

**Notebook cells:** To edit notebook cells through marimo's editor and use its reactive execution model, start the notebook with:

```bash
uv run marimo edit optimization-bench.py
```

## Image builds and publication

To prepare a container environment for these workflows, choose an image target with the required compilers and libraries, then build it locally with Docker or use GitHub Actions to build and publish it to GitHub Container Registry (GHCR). Both build paths use the same [Dockerfile](Dockerfile).


### Image targets

All targets share Python 3.15.3, uv 0.14.0, and a CPU stack comprising GCC/G++/GFortran 15/16, Clang 22/23, Flang 23, GNU OpenMP, LLVM OpenMP 23, and OpenBLAS 0.3.x.

| Target | Base OS | Compiler and library environment |
| --- | --- | --- |
| `ubuntu` | Ubuntu 26.04 | Shared CPU stack |
| `ubuntu-intel` | Ubuntu 26.04 | Shared CPU stack plus Intel oneAPI compilers and MKL 2026.3.0 |
| `ubuntu-cuda` | Ubuntu 26.04 | Shared CPU stack plus CUDA 13.3.1 development tools |
| `fedora` | Fedora 45 | Shared CPU stack |
| `fedora-intel` | Fedora 45 | Shared CPU stack plus Intel oneAPI compilers and MKL 2026.3.0 |

The [Dockerfile](Dockerfile) pins base images by digest, fixes Python, uv, and Intel releases, and selects explicit compiler majors. Build guards reject unexpected stack versions. Python dependencies are locked in `uv.lock`; system-package updates within the declared constraints can change subsequent builds. GPU benchmarks are not yet implemented.

### Local Docker build

From the repository root, build a target and load the resulting image into the local Docker image store:

```bash
docker buildx build \
  --platform linux/amd64 \
  --target ubuntu \
  --load \
  --tag optimization-bench:ubuntu \
  .
```

Replace `ubuntu` in the target and tag to build another environment. This produces a local OCI-compatible image for the [Docker](#docker-deployment) instructions.

### GitHub Actions

The [publication workflow](.github/workflows/publish-image.yml) builds one selected target per run and publishes two formats to GitHub Container Registry (GHCR):

| Format | Example target tag | Deployment |
| --- | --- | --- |
| OCI | `ghcr.io/<owner>/<repo>:ubuntu` | [Docker](#docker-deployment) and [Kubernetes](#kubernetes-deployment) |
| SIF | `oras://ghcr.io/<owner>/<repo>-sif:ubuntu` | [Slurm with Apptainer](#slurm-deployment) |

The workflow publishes a versioned OCI image, verifies it by digest, then converts it to SIF. Before updating convenience tags, it verifies the SIF's stack, notebook HTTP startup, and integrity after publication and download.

Published images target `linux/amd64`. Pushes to `main` build the target configured through repository variable `DOCKER_TARGET`, defaulting to `ubuntu`. For a manual build, select the branch and target in GitHub Actions.

Only successful verification on `main` permits updates to convenience tags such as `:ubuntu`. OCI and SIF tags are updated separately. For reproducible deployments or builds from other branches, use the versioned tags or digest references reported by a successfully completed workflow run.


## Docker deployment

### Image selection

Use an OCI image from [Image builds and publication](#image-builds-and-publication).
Select a locally built image:

```bash
OB_IMAGE=optimization-bench:ubuntu
```

Or select and download a published GHCR image:

```bash
OB_IMAGE='ghcr.io/<owner>/<repo>:ubuntu'
docker pull "$OB_IMAGE"
```

For a private GHCR image, run `docker login ghcr.io` before pulling.

### Development modes

Choose how source code and Python dependencies are provided:

| Mode | Source | Python environment |
| --- | --- | --- |
| Static | Image | Image |
| Source development | Local checkout | Image |
| Dependency development | Local checkout | Writable environment |

The commands below request profiling capabilities;
counter availability also depends on the host's profiling policy.

**Static mode**

Run the notebook with the source and dependencies contained in the image:

```bash
docker run --rm -it \
  --cap-add PERFMON \
  --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:2718:2718 \
  "$OB_IMAGE"
```

Open [`http://localhost:2718`](http://localhost:2718) after starting the container. 

Files created only inside this container are removed when it exits.

**Source development mode**

From the repository root, mount the checkout and use the image's Python
environment:

```bash
docker run --rm -it \
  --user "$(id -u):$(id -g)" \
  --cap-add PERFMON \
  --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:2718:2718 \
  -v "$PWD:/work/repo" \
  --workdir /work/repo \
  -e NUMBA_CACHE_DIR=/work/repo/.build/numba-cache \
  -e XDG_CACHE_HOME=/tmp/cache \
  -e XDG_STATE_HOME=/tmp/state \
  -e XDG_CONFIG_HOME=/tmp/config \
  "$OB_IMAGE" \
  /opt/optimization-bench-venv/bin/python \
  -m marimo run optimization-bench.py \
  --host 0.0.0.0 \
  --port 2718 \
  --headless
```

Open [`http://localhost:2718`](http://localhost:2718) after starting the container.
Replace `marimo run` with `marimo edit` to edit notebook cells in the browser.
Apply source changes as described under [Notebook execution and development](#notebook-execution-and-development).

**Dependency development mode**

From the repository root, prepare writable directories for the Python
environment and package cache:

```bash
mkdir -p .venv-docker .uv-cache-docker
```

Start the container, synchronize dependencies, and launch the notebook:

```bash
docker run --rm -it \
  --user "$(id -u):$(id -g)" \
  --cap-add PERFMON \
  --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:2718:2718 \
  -v "$PWD:/work/repo" \
  -v "$PWD/.venv-docker:/work/.venv" \
  -v "$PWD/.uv-cache-docker:/work/.cache/uv" \
  --workdir /work/repo \
  -e UV_PROJECT_ENVIRONMENT=/work/.venv \
  -e UV_CACHE_DIR=/work/.cache/uv \
  -e UV_LINK_MODE=copy \
  -e NUMBA_CACHE_DIR=/work/repo/.build/numba-cache \
  -e XDG_CACHE_HOME=/tmp/cache \
  -e XDG_STATE_HOME=/tmp/state \
  -e XDG_CONFIG_HOME=/tmp/config \
  "$OB_IMAGE" \
  bash -c 'uv sync && exec /work/.venv/bin/python -m marimo run optimization-bench.py --host 0.0.0.0 --port 2718 --headless'
```

Open [`http://localhost:2718`](http://localhost:2718) after starting the container.
Replace `marimo run` with `marimo edit` to edit notebook cells. After changing Python dependencies, stop the container and repeat the command to synchronize the environment and restart the notebook.

Keep separate environments when switching between image targets.


### Local cleanup

The `--rm` option removes each container when it exits. Downloaded images,
mounted source files, generated reports, and the `.venv-docker` and
`.uv-cache-docker` directories remain on the host.


## Kubernetes deployment

Use an OCI image from [Image builds and publication](#image-builds-and-publication).
Run the following commands from the repository root, using the kubeconfig for your cluster.

### Image selection

**Locally built image**

For MicroK8s, import the image into its container runtime:

```bash
docker save optimization-bench:ubuntu | microk8s ctr image import -
```

On a cluster with multiple nodes, make the image available on every node eligible
to run the pod.

Select the imported image:

```bash
OB_IMAGE_REPOSITORY=optimization-bench
OB_IMAGE_TAG=ubuntu
OB_IMAGE_PULL_POLICY=Never
```

**Published GHCR image**

Select the repository and target tag:

```bash
OB_IMAGE_REPOSITORY='ghcr.io/<owner>/<repo>'
OB_IMAGE_TAG=ubuntu
OB_IMAGE_PULL_POLICY=Always
```

For a private image, create the namespace once if it does not already exist:

```bash
kubectl --kubeconfig ~/kube.conf create namespace optimization-bench
```

Create the registry pull secret:

```bash
kubectl --kubeconfig ~/kube.conf \
  --namespace optimization-bench \
  create secret docker-registry ghcr-optimization-bench \
  --docker-server=ghcr.io \
  --docker-username='<github-username>' \
  --docker-password='<github-token-with-read-packages>'
```

When using this secret, add the following flag to the installation command below:

```text
--set 'imagePullSecrets[0].name=ghcr-optimization-bench'
```

### Initial deployment

Install the Helm chart with the selected image:

```bash
helm --kubeconfig ~/kube.conf upgrade --install optimization-bench \
  ./charts/optimization-bench \
  --namespace optimization-bench \
  --create-namespace \
  --reuse-values \
  --set image.repository=$OB_IMAGE_REPOSITORY \
  --set image.tag=$OB_IMAGE_TAG \
  --set image.pullPolicy=$OB_IMAGE_PULL_POLICY
```

A new release starts in static mode. For workspace development, configure one of the modes below before connecting to the notebook.

### Development modes

| Mode | Source | Python environment |
| --- | --- | --- |
| Static | Image | Image |
| Source development | Workspace PVC | Image |
| Dependency development | Workspace PVC | Workspace PVC |

Workspace modes require a writable PVC and a suitable StorageClass. Set
`workspace.storageClassName` and `workspace.size` when the defaults do not fit
your cluster.

The chart starts marimo in run mode. Edit source and notebook files locally,
then copy them into the workspace. Stop active benchmarks before copying files or changing deployment settings.

**Static mode**

Use the source and Python environment contained in the image. A new release
already uses this mode; no additional settings are required.

Files written only to the container filesystem are lost when the pod is replaced.

**Source development mode**

Enable the workspace while retaining the image's Python environment:

```bash
helm --kubeconfig ~/kube.conf upgrade optimization-bench ./charts/optimization-bench \
  --namespace optimization-bench \
  --reuse-values \
  --set workspace.enabled=true \
  --set app.dir=/work/repo \
  --set app.notebookPath=/work/repo/optimization-bench.py \
  --set 'extraEnv[0].name=UV_PROJECT_ENVIRONMENT' \
  --set 'extraEnv[0].value=/opt/optimization-bench-venv' \
  --set 'extraEnv[1].name=UV_NO_SYNC' \
  --set-string 'extraEnv[1].value=1'
```

On first use, the container waits for the notebook files to be copied into the workspace.

Find the running pod and assign its name:

```bash
kubectl --kubeconfig ~/kube.conf \
  --namespace optimization-bench \
  get pods

OB_POD='<running-pod-name>'
```

From the local repository root, copy the application files:

```bash
tar \
  --exclude='__pycache__' \
  --exclude='scripts/asm_output' \
  -cf - \
  pyproject.toml uv.lock README.md optimization-bench.py src scripts \
  | kubectl --kubeconfig ~/kube.conf \
      --namespace optimization-bench \
      exec -i "$OB_POD" -- tar -xf - -C /work/repo
```

Restart the deployment to load the copied notebook and modules:

```bash
kubectl --kubeconfig ~/kube.conf \
  --namespace optimization-bench \
  rollout restart deployment/optimization-bench-optimization-bench
```

The PVC is separate from the local checkout. Repeat the copy and restart steps after local changes, obtaining the current pod name before copying.

**Dependency development mode**

Populate the workspace using the source-development instructions, then select a writable Python environment and package cache:

```bash
helm --kubeconfig ~/kube.conf upgrade optimization-bench ./charts/optimization-bench \
  --namespace optimization-bench \
  --reuse-values \
  --set workspace.enabled=true \
  --set app.dir=/work/repo \
  --set app.notebookPath=/work/repo/optimization-bench.py \
  --set 'extraEnv[0].name=UV_PROJECT_ENVIRONMENT' \
  --set 'extraEnv[0].value=/work/.venv' \
  --set 'extraEnv[1].name=UV_CACHE_DIR' \
  --set 'extraEnv[1].value=/work/.cache/uv' \
  --set 'extraEnv[2].name=UV_LINK_MODE' \
  --set 'extraEnv[2].value=copy'
```

On startup, the chart synchronizes dependencies before launching marimo.

After dependency changes, copy the updated application files into the current pod and restart the deployment. The new pod synchronizes the environment before starting the notebook.

### Notebook access

Wait for the deployment, then forward its service port:

```bash
kubectl --kubeconfig ~/kube.conf \
  --namespace optimization-bench \
  rollout status deployment/optimization-bench-optimization-bench \
  --timeout=10m

kubectl --kubeconfig ~/kube.conf \
  --namespace optimization-bench \
  port-forward svc/optimization-bench-optimization-bench 2718:2718
```

Open [`http://localhost:2718`](http://localhost:2718). Keep the forwarding terminal open and run subsequent commands in another terminal. Reconnect port forwarding after a pod restart.

### Profiling

The default chart does not request additional profiling capabilities. Enable them with:

```bash
helm --kubeconfig ~/kube.conf upgrade optimization-bench \
  ./charts/optimization-bench \
  --namespace optimization-bench \
  --reuse-values \
  --set profiling.enabled=true
```

The cluster must permit the requested capabilities and seccomp configuration. Performance-counter availability also depends on the worker node's kernel policy and hardware.


### Stop the deployment

After finishing benchmarks and retaining any files stored outside the workspace PVC, stop the notebook while preserving the workspace:

```bash
kubectl --kubeconfig ~/kube.conf \
  --namespace optimization-bench \
  scale deployment/optimization-bench-optimization-bench --replicas=0
```

Resume it with:

```bash
kubectl --kubeconfig ~/kube.conf \
  --namespace optimization-bench \
  scale deployment/optimization-bench-optimization-bench --replicas=1
```

Closing port forwarding only disconnects the browser; it does not stop the pod.



### Cleanup

The workspace PVC belongs to the Helm release. Uninstalling the release also removes that PVC and can delete its stored data. Export and verify required workspace data before removing the release.

Helm releases are uninstalled with:

```bash
helm --kubeconfig ~/kube.conf uninstall optimization-bench \
  --namespace optimization-bench
```

To delete the GHCR pull secret:

```bash
kubectl --kubeconfig ~/kube.conf -n optimization-bench delete secret ghcr-optimization-bench
```

After all project resources have been removed delete the namespace:

```bash
kubectl --kubeconfig ~/kube.conf delete namespace optimization-bench
```

For MicroK8s, imported images from the MicroK8s container runtime are removed by target:

```bash
microk8s ctr images rm docker.io/library/optimization-bench:ubuntu
```

To confirm that all local images are gone:

```bash
microk8s ctr images ls | grep optimization-bench
```

## Slurm deployment

Run the notebook with Apptainer on a Slurm compute node. After selecting the
image, follow [Interactive session](#interactive-session) and choose a development mode, or use [Batch submission and automation](#batch-submission-and-automation).
Both paths use [SSH tunneling](#notebook-access-1) to connect from your local machine.
If SSH access to the allocated compute node is prohibited, use the site's
notebook proxy or documented forwarding procedure.

Load the site's Apptainer module where required. Replace account, partition,
repository, and SSH placeholders with site-specific values. Profiling requires site-approved performance-counter access.


### Image selection

Use the SIF published through [GitHub Actions](#github-actions). On the login node, select the image and a workspace visible from both login and compute nodes:

```bash
export OB_WORKSPACE="$HOME/optimization-bench-work"
export OB_IMAGE_TAG=ubuntu
export OB_IMAGE_REF="oras://ghcr.io/<owner>/<repo>-sif:$OB_IMAGE_TAG"
export OB_SIF="$OB_WORKSPACE/images/$OB_IMAGE_TAG.sif"
export OB_PORT=2718

mkdir -p "$OB_WORKSPACE/images" "$OB_WORKSPACE/sessions"
```

For a private image, authenticate before downloading:

```bash
apptainer registry login \
  --username '<github-username>' \
  docker://ghcr.io
```

Download the image once and reuse it for subsequent sessions:

```bash
apptainer pull --disable-cache "$OB_SIF" "$OB_IMAGE_REF"
```

The staged SIF is reused unchanged, even if its published tag is updated. To use a newer image, download it under a new filename and set `OB_SIF` to that file before starting another session.

### Interactive session

Request an allocation from the login node:

```bash
salloc \
  --account='<account>' \
  --partition='<partition>' \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=4 \
  --mem=8G \
  --time=01:00:00
```

Start a shell on the allocated compute node:

```bash
srun --cpu-bind=cores --pty bash -l
```

Inside that shell, prepare the session's output directories:

```bash
OB_SESSION_DIR="$(mktemp -d "$OB_WORKSPACE/sessions/interactive.XXXXXX")"
mkdir -p "$OB_SESSION_DIR/build" "$OB_SESSION_DIR/asm_output"

printf 'Job: %s\nNode: %s\nPort: %s\n' \
  "$SLURM_JOB_ID" "$(hostname -f)" "$OB_PORT"
```


### Development modes

Run these commands in the interactive compute-node shell.

| Mode | Source | Python environment |
| --- | --- | --- |
| Static | Image | Image |
| Source development | Workspace checkout | Image |
| Dependency development | Workspace checkout | Writable environment |

The bindings below provide writable storage for builds, benchmark files, and assembly reports.

**Static mode**

Run the source and Python environment contained in the image:

```bash
apptainer exec \
  --cleanenv \
  --bind "$OB_SESSION_DIR/build:/app/.build" \
  --bind "$OB_SESSION_DIR/asm_output:/app/scripts/asm_output" \
  --pwd /app \
  --env NUMBA_CACHE_DIR=/app/.build/numba-cache \
  "$OB_SIF" \
  /opt/optimization-bench-venv/bin/python \
  -m marimo run optimization-bench.py \
  --host 127.0.0.1 --port "$OB_PORT" --headless --token
```

Follow the instructions below to connect to the notebook via [SSH tunneling](#notebook-access-1).


**Source development mode**

Clone the repository once:

```bash
git clone \
  'https://github.com/<owner>/<repo>.git' \
  "$OB_WORKSPACE/repo"
```

Run the checkout with the image's Python environment:

```bash
apptainer exec \
  --cleanenv \
  --bind "$OB_WORKSPACE/repo:/work/repo" \
  --bind "$OB_SESSION_DIR/build:/work/repo/.build" \
  --bind "$OB_SESSION_DIR/asm_output:/work/repo/scripts/asm_output" \
  --pwd /work/repo \
  --env NUMBA_CACHE_DIR=/work/repo/.build/numba-cache \
  "$OB_SIF" \
  /opt/optimization-bench-venv/bin/python \
  -m marimo run optimization-bench.py \
  --host 127.0.0.1 --port "$OB_PORT" --headless --token
```

Follow the instructions below to connect to the notebook via [SSH tunneling](#notebook-access-1).


**Dependency development mode**

Clone the repository as shown under source development mode, then prepare a writable environment and package cache:

```bash
OB_ENV_DIR="$OB_WORKSPACE/environments/$OB_IMAGE_TAG"
mkdir -p "$OB_ENV_DIR" "$OB_WORKSPACE/uv-cache"
```

Synchronize dependencies and start the notebook:

```bash
apptainer exec \
  --cleanenv \
  --bind "$OB_WORKSPACE/repo:/work/repo" \
  --bind "$OB_SESSION_DIR/build:/work/repo/.build" \
  --bind "$OB_SESSION_DIR/asm_output:/work/repo/scripts/asm_output" \
  --bind "$OB_ENV_DIR:/work/.venv" \
  --bind "$OB_WORKSPACE/uv-cache:/work/.cache/uv" \
  --pwd /work/repo \
  --env UV_PROJECT_ENVIRONMENT=/work/.venv \
  --env UV_CACHE_DIR=/work/.cache/uv \
  --env UV_LINK_MODE=copy \
  --env NUMBA_CACHE_DIR=/work/repo/.build/numba-cache \
  --env "MARIMO_PORT=$OB_PORT" \
  "$OB_SIF" \
  bash -c 'uv sync && exec /work/.venv/bin/python -m marimo run optimization-bench.py --host 127.0.0.1 --port "$MARIMO_PORT" --headless --token'
```

Follow the instructions below to connect to the notebook via [SSH tunneling](#notebook-access-1).


### Batch submission and automation

This sample batch job uses the source and Python environment contained in the SIF. Save the following as `optimization-bench.sbatch` in your submission directory:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=optimization-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=optimization-bench-%j.log

set -euo pipefail
umask 077

# Load the site's Apptainer module here if required.

: "${OB_WORKSPACE:?Set OB_WORKSPACE}"
: "${OB_SIF:?Set OB_SIF}"
: "${OB_IMAGE_REF:?Set OB_IMAGE_REF}"

OB_PORT="${OB_PORT:-2718}"
OB_SESSION_DIR="$OB_WORKSPACE/sessions/$SLURM_JOB_ID"

mkdir -p "$OB_WORKSPACE/sessions"
mkdir "$OB_SESSION_DIR"
mkdir "$OB_SESSION_DIR/build" "$OB_SESSION_DIR/asm_output"

OB_JOB_SIF="$OB_SIF"
if [[ ! -f "$OB_JOB_SIF" ]]; then
  OB_JOB_SIF="$OB_SESSION_DIR/image.sif"
  apptainer pull --disable-cache "$OB_JOB_SIF" "$OB_IMAGE_REF"
fi

printf 'Node: %s\nRequested port: %s\nNotebook log: %s\n' \
  "$(hostname -f)" "$OB_PORT" "$OB_SESSION_DIR/marimo.log"

exec srun --cpu-bind=cores \
  apptainer exec \
    --cleanenv \
    --bind "$OB_SESSION_DIR/build:/app/.build" \
    --bind "$OB_SESSION_DIR/asm_output:/app/scripts/asm_output" \
    --pwd /app \
    --env NUMBA_CACHE_DIR=/app/.build/numba-cache \
    "$OB_JOB_SIF" \
    /opt/optimization-bench-venv/bin/python \
    -m marimo run /app/optimization-bench.py \
    --host 127.0.0.1 --port "$OB_PORT" --headless --token \
    > "$OB_SESSION_DIR/marimo.log" 2>&1
```

With the image variables set as above, submit the job:

```bash
OB_SUBMISSION="$(
  sbatch --parsable \
    --account='<account>' \
    --partition='<partition>' \
    --export=ALL \
    optimization-bench.sbatch
)"

OB_JOB_ID="${OB_SUBMISSION%%;*}"
```

Check its state and connection details:

```bash
squeue --jobs="$OB_JOB_ID"
cat "optimization-bench-$OB_JOB_ID.log"
```

Once the job is running, follow the private notebook log until marimo reports its address and authentication token:

```bash
tail -F "$OB_WORKSPACE/sessions/$OB_JOB_ID/marimo.log"
```

### Notebook access

After marimo reports its address and authentication token, open a separate
terminal on your local machine and establish the tunnel:

```bash
ssh -N \
  -o ExitOnForwardFailure=yes \
  -J '<user>@<login-node>' \
  -L '127.0.0.1:2718:127.0.0.1:<remote-port>' \
  '<user>@<compute-node>'
```

Use the compute-node hostname and actual notebook port from the interactive
session or batch log. Keep the tunnel open and visit
[`http://127.0.0.1:2718`](http://127.0.0.1:2718), using the token reported by marimo.


## License

The source code in this repository is licensed under the MIT License.

Docker images built from this repository include third-party dependencies governed by their respective licenses.
