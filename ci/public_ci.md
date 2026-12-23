# Public build CI

The GitHub Actions workflow builds wheels for same-repository PRs targeting
`main` or `dev/preview-opensource`, and for pushes to those branches. Draft,
WIP, and documentation-only PRs are skipped. Fork PRs are not run on the
current self-hosted runner; they require an isolated runner policy first.

Set the repository variable `DEEPKLOX_BUILD_RUNNER` to the build runner label.
PRs use `Dockerfile.xpu`; the image is reused only on the same Docker host when
the Dockerfile, platform, and `DEEPKLOX_IMAGE_CACHE_VERSION` match. Dockerfiles
using `COPY`, `ADD`, or build mounts are rebuilt on every run. Change the cache
version to trigger an image build; Docker may still reuse cached layers.

When a runner needs a network proxy, configure `DEEPKLOX_HTTP_PROXY`,
`DEEPKLOX_HTTPS_PROXY`, and optionally `DEEPKLOX_NO_PROXY` as repository
variables or secrets. Secrets take precedence; use them for proxy credentials.
Standard proxy environment variables on the runner are also supported. The
workflow forwards configured proxies to Docker builds and build containers;
Docker image pulls may additionally require proxy configuration on the daemon.
No proxy settings are required by the workflow when direct access works.

Push builds use `pytorch/manylinux2_28-builder:xpu-v2.16.0-rc4`. The derived
image installs the same public IGC 2.43.9 and ocloc 26.44 patch as the PR
image. Because those binaries require a newer glibc, only the ocloc subprocess
uses an isolated Ubuntu runtime; the wheel build retains the manylinux system
libraries. Keep the patch versions and checksums in the two Dockerfiles in sync.
The merge image is reused on the same Docker host when its Dockerfile, ocloc
wrapper, Docker ignore files, platform, pulled base images, and
`DEEPKLOX_IMAGE_CACHE_VERSION` match. Both base images are pulled to detect
updates. Unrecognized `COPY`, `ADD`, or build mounts disable reuse; a new cache
version triggers a build but does not force Docker to refresh cached layers.
A manual run without a PR number builds the selected branch with this image
when the workflow is available for manual dispatch on the default branch. Both
builds use Python 3.14, source the checked-out `ci/ci_env.sh` build flags,
install the resulting wheel, check the installed package and native extension
imports, and run CPU MoE prepack tests without an XPU. The wheel and build log
are uploaded as GitHub Actions artifacts.

PR and merge wheel builds require ccache and keep separate persistent caches
on the build runner, outside the checkout directory. Merge builds install
ccache in an image derived from the specified PyTorch builder. Each cache is
limited to 20 GB by default; set `DEEPKLOX_CCACHE_MAXSIZE` to change it. Cache
statistics are printed before and after each build. Caches are runner-local,
so replacing a runner or scheduling on a different host starts with a cold cache.

PR GPU UT and microbenchmark validation are disabled by default. Set
`DEEPKLOX_RUN_UT` or `DEEPKLOX_RUN_MICROBENCH` to `true` to enable either
validation independently.
Set `DEEPKLOX_TEST_RUNNER` to a CRI XPU runner label when enabling them. The
test runner reuses the PR image if present, or builds it from the same commit.
Rebuilding on a different runner can pick up changed upstream packages; use a
shared image registry or preloaded image when identical build environments are
required.
UT runs the DeepKLOX and SYCL-TLA groups with the existing skiplist.

Microbenchmark pins the current repository's latest `main` at validation start
and compares it with the PR merge wheel using the smoke kernel list. It reuses
the successful merge build's Actions artifact for that exact commit when
available; if the build is still running, the artifact is expired or missing,
or the download, installation or import fails, it builds the base locally with
the PR checkout's `ci/ci_env.sh` flags. The selected commit and source are
recorded in the validation artifacts. Merge artifacts
are retained for 30 days. For preview validation before publication, set
`DEEPKLOX_MICROBENCH_BASE_REF` to the preview branch; leave it unset in the
public repository to use `main`.
`DEEPKLOX_MICROBENCH_MAX_JOBS` limits parallel baseline compilation (default
`32`). Validation logs and benchmark reports are uploaded as artifacts.