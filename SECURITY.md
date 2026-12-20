# Security policy

## Supported versions

Only the latest release receives fixes.

## Reporting a vulnerability

Use GitHub's private vulnerability reporting: open the repository's Security tab and choose
"Report a vulnerability". If that is not available to you, open an issue that says you have a
security report and asks for a private channel, without any detail of the problem. Please do not
post an exploit in a public issue.

You should get a first reply within a week. A fix or a written assessment follows as soon as the
problem is understood.

## What is in scope

kernelforge compiles and runs code, so the questions below are the interesting ones:

- **Generated source.** A schedule reaches the generator only after validation, and only enum
  values and integers are substituted into the emitted C++. Text from a model, including its
  explanation of a schedule, never reaches the source. A way to get other text into a generated
  file is a vulnerability.
- **Loaded libraries.** `kf-bench` loads generated shared libraries with `dlopen`, so loading is
  code execution. Treat a library or a compile cache from an untrusted source as untrusted code.
  The cache lives under `KF_CACHE_DIR` (default `~/.cache/kernelforge/kernels`).
- **Threads.** A generated library that references `pthread_create` is rejected; a bypass is in
  scope.
- **The model key.** The key for the hosted models is read from the environment variable
  `DO_MODEL_ACCESS_KEY` and appears only in the request's authorization header. It is not written to
  a file, a log or a transcript. Anything that leaks it is in scope.
- **Path and secret hygiene of committed results.** Result files must contain no absolute local
  path. `scripts/check-hygiene.sh` checks that.

## Out of scope

- Performance problems, and wrong results from a schedule outside the frozen spaces.
- Findings that need an attacker who can already run code on your machine, or who can already
  write to your compile cache.
- Vulnerabilities in the hosted model service or in third-party dependencies, which should be
  reported to their own maintainers. Dependency versions are pinned in `uv.lock`.
