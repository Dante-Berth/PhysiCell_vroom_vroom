Tools used for REPORT.md (paths are relative to this folder).

- `sampler.c`: LD_PRELOAD SIGPROF sampler with call stacks (perf is blocked here, `perf_event_paranoid=4`).
  `gcc -O2 -shared -fPIC -o sampler.so sampler.c`, then
  `SAMPLER_EXE=project SAMPLER_OUT=prof LD_PRELOAD=./sampler.so ./project cfg.xml`;
  `python3 stacks.py prof prof.maps ./project` prints inclusive time and the callers of libc/hash-map time.
  Build the binary with `EXTRA_FLAGS=-g` (no codegen change) so addr2line can resolve inlined frames.
- `run_classic.sh`, `same_outputs.sh`, `ab_time.sh`: run the classic binary in a scratch dir, byte-compare outputs, interleaved A/B timing.
- `matdiff.py A.mat B.mat`: value-level diff of two BioFVM .mat files (which rows, how many ulps).
- `physigym_summ.py DIR`: per-step hash identity and ms/step from `exploration/lod2d_bench/drive.py` JSONs.
