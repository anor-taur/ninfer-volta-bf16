# Qwen4 external BF16 Engram on V100

This branch pairs the [neroued mixed-precision model](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer)
with [WaveCut's standalone BF16 table](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3).
Only the PLE lookup table changes. The main file still provides the 280-byte hash resource, tokenizer,
projections, draft weights and vision tower. No conversion is required.

## Separate checkout and build

Run these Bash blocks on Ubuntu 24.04 with your existing CUDA 12.8 toolkit and Hugging Face CLI.
The destination should be new. Keep the original checkout and main artifact in place.

```bash
(
  set -e
  dst=/opt/ai/ninfer-volta-bf16
  test ! -e "$dst" || { echo "Destination already exists: $dst"; exit 1; }
  sudo install -d -m 0755 -o "$(id -un)" -g "$(id -gn)" "$dst"
  git clone --recurse-submodules --single-branch --branch bf16-engram \
    https://github.com/mylordmonkeyman/ninfer-volta.git "$dst"
  cd "$dst"
  git log -1 --oneline
  sudo apt-get update
  sudo apt-get install -y gcc-13 g++-13 cmake ninja-build pkg-config libhwloc-dev \
    liburing-dev libjpeg-dev libavformat-dev libavcodec-dev libavutil-dev \
    libswscale-dev libcurl4-openssl-dev numactl python3 curl
  export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 CUDA_HOME=/usr/local/cuda-12.8
  export PATH="$CUDA_HOME/bin:$PATH"
  cmake --preset v100-release -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DNINFER_ENABLE_DISTRIBUTED=OFF
  cmake --build --preset v100-release --parallel 2
  cmake --preset v100-release -DBUILD_TESTING=ON
  cmake --build --preset v100-release --parallel 2 --target ninfer_ple_bf16_test ninfer_cli_options_test
  ctest --test-dir build/v100-release -R '^ninfer_(ple_bf16|cli_options)_test$' \
    --no-tests=error --output-on-failure
  cmake --preset v100-release -DBUILD_TESTING=OFF
)
```

The test build reuses the release objects. The two tests need no weights or GPU inference.
For the existing disk/host integration fixtures, use the project's Python test environment and
io_uring prerequisites in [tests/README.md](../../tests/README.md).

## Download and verify only the external file

The revision, whole-file byte count and SHA-256 below come from the
[pinned NInfer-all catalog](https://github.com/iamwavecut/ninfer-all/blob/c7d90df07f5df7817d3eabf58134547d4381ebd0/scripts/model-catalog.txt).
The descriptor's `table_sha256` covers only the row payload. Verify the entire download once
before serving. Startup validates the descriptor and file geometry without rehashing 38 GiB.

```bash
(
  set -e
  dir=/var/lib/llama/models/qwen4-35b-a3b-ninfer
  test -r "$dir/qwen4_35b_a3b.ninfer"
  df -h "$dir"
  if [ ! -d "$dir/engram" ]; then
    sudo install -d -m 0755 -o "$(id -un)" -g "$(id -gn)" "$dir/engram"
  fi
  cd "$dir/engram"
  file=Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer
  hf download WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3 "$file" \
    --revision 92204f96be61cf515011bebe002f70685f4e0f5c --local-dir .
  test "$(stat -c %s "$file")" = 40960921600
  printf '%s  %s\n' 2dae82829102881527d4f8401146638d121c784cdbd622dd7661d9a6ae3d5c7b "$file" | sha256sum -c -
)
```

Proceed after the file reports `OK`. The account running the server needs read access to both files.

## NUMA and launch

```bash
numactl --hardware
nvidia-smi topo -m
grep -E 'MemAvailable|SwapFree' /proc/meminfo
grep -E 'MemTotal|MemFree|FilePages|Shmem|Dirty|Writeback|Unevictable' /sys/devices/system/node/node0/meminfo
grep Mems_allowed_list /proc/self/status
```

With an even 64 GiB per node, the 38.15 GiB table and 8 GiB engine reserve leave at most
17.85 GiB on node 0 before the OS, media, other processes, model staging and runtime allocations.
Check the actual node layout and GPU proximity. Prefer node 0 with fallback until you have measured
local headroom. The loader caps global available memory by an estimate from allowed nodes, accounting
for the bind mask and potentially reclaimable file cache. It charges pending weights and runtime costs
and refuses an insufficient budget. Linux must allow `get_mempolicy` and access to node meminfo.
This estimate cannot guarantee against concurrent allocations or a tighter service memory limit.

Stop other inference on GPU 0 first. If the existing alias is managed by llama-swap, unload it when idle
and avoid requests from Open WebUI during standalone tests.

```bash
curl -fsS -X POST http://127.0.0.1:9292/api/models/unload/qwen4-35b-a3b-volta
nvidia-smi -i 0
bash /opt/ai/ninfer-volta-bf16/docs/bf16-engram/serve.sh bf16 8095 preferred
```

[serve.sh](serve.sh) uses CPU node 0 and `--preferred=0`. Use just one of the following alternatives
after stopping the previous process with Ctrl+C.

```bash
# Strict node 0 when it has enough headroom
bash /opt/ai/ninfer-volta-bf16/docs/bf16-engram/serve.sh bf16 8095 strict
# Stripe across both nodes if required
bash /opt/ai/ninfer-volta-bf16/docs/bf16-engram/serve.sh bf16 8095 interleave
```

Expect an external path, BF16, Host, 40,960,917,504 payload bytes, 160,003,584 rows and width 128.
Inspect memory with `numastat -p "$(pgrep -n -x ninfer-serve)"` and `nvidia-smi -i 0`.
From another terminal, after the server is ready, run

```bash
curl -fsS http://127.0.0.1:8095/health
curl -fsS http://127.0.0.1:8095/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-volta-bf16","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":256,"temperature":0}' | python3 -m json.tool
```

The shared configuration for `ninfer`, `ninfer-serve`, the inference benchmark and `ninfer-perplexity`
accepts `--ngram-table FILE --ple-placement host`. Equivalent TOML follows. Paths in a TOML file
resolve relative to its directory. Omit `ngram_table` for the embedded NF4 table.

```toml
[model]
path = "/var/lib/llama/models/qwen4-35b-a3b-ninfer/qwen4_35b_a3b.ninfer"
ngram_table = "/var/lib/llama/models/qwen4-35b-a3b-ninfer/engram/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"

[engine]
ple_placement = "host"
```

## Measure the same requests on both tables

Run each pair in separate terminals with only one server alive. Stop each server before the next
launch. Keep the same CPU and memory policy for both. The first mode retains the original automatic
NF4 placement. If the log reports device or disk placement, repeat both NF4 commands with
`nf4-host` for an isolated host comparison.

```bash
# Terminal 1
bash /opt/ai/ninfer-volta-bf16/docs/bf16-engram/serve.sh nf4 8095 preferred
# Terminal 2 after startup
python3 /opt/ai/ninfer-volta-bf16/docs/bf16-engram/bench.py nf4 | tee "$HOME/ninfer-nf4.csv"
```

```bash
# Terminal 1 after stopping NF4
bash /opt/ai/ninfer-volta-bf16/docs/bf16-engram/serve.sh bf16 8095 preferred
# Terminal 2 after startup
python3 /opt/ai/ninfer-volta-bf16/docs/bf16-engram/bench.py bf16 | tee "$HOME/ninfer-bf16.csv"
```

The sweep warms up once, then sends three rounds at eight word counts with a 1,024-token output cap.
It records actual computed and cached tokens, output length, prefill seconds, prefill and decode rates
and DFlash2 acceptance from the server's `timings`. Compare medians for similar token counts and
cache hits. Early EOS and different draft acceptance can affect the comparison. The prompts are
synthetic and differ from earlier benchmark corpora. For a short check append
`--rounds 1 --words 1024 4096` to the Python command before the pipe.
Validate prefix reuse with repeated prompts, vision with an image and separate MTP operation on the V100.
Check quality on representative tasks separately.

## llama-swap

Stop the standalone process. Locate the running configuration and back it up. These commands assume
a system service named `llama-swap` with an absolute `-config` or `--config` argument.
If it runs another way, use its actual config path and reload mechanism.

```bash
systemctl show llama-swap -p ExecStart -p User -p MemoryMax
cfg=$(sudo python3 - <<'PY'
from pathlib import Path
import subprocess
pid = subprocess.check_output(["systemctl", "show", "llama-swap", "-p", "MainPID", "--value"], text=True).strip()
args = Path("/proc", pid, "cmdline").read_bytes().decode().strip("\0").split("\0")
for i, arg in enumerate(args):
    key, sep, val = arg.partition("=")
    if key in ("-config", "--config"):
        print((Path("/proc", pid, "cwd") / (val if sep else args[i+1])).resolve(strict=True))
        break
else:
    raise SystemExit("Check the config path in ExecStart")
PY
)
if test -n "$cfg" && sudo test -f "$cfg"; then
  sudo cp -a -- "$cfg" "$cfg.bak.$(date +%Y%m%d-%H%M%S)"
  sudoedit "$cfg"
fi
```

Merge this entry into the existing `models` mapping, retaining the NF4 alias. Set the top-level
`healthCheckTimeout` to at least 600 seconds if startup needs it. Do not duplicate YAML keys.
If using custom groups or a matrix, place both aliases in the same mutually exclusive GPU set.

```yaml
healthCheckTimeout: 600
models:
  qwen4-35b-a3b-volta-bf16:
    cmd: /bin/bash /opt/ai/ninfer-volta-bf16/docs/bf16-engram/serve.sh bf16 ${PORT} preferred
    proxy: http://127.0.0.1:${PORT}
    checkEndpoint: /health
```

Restart when idle. Open WebUI can continue using the same OpenAI-compatible endpoint on port 9292.

```bash
sudo systemctl restart llama-swap
curl -fsS --retry 10 --retry-connrefused http://127.0.0.1:9292/v1/models
curl -fsS http://127.0.0.1:9292/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-volta-bf16","messages":[{"role":"user","content":"What is 7 times 8?"}],"max_tokens":256}' | python3 -m json.tool
```

Add your usual Authorization header if the proxy requires one. To revert, select the existing NF4
alias, or stop the new server and launch the original checkout. No model file was repacked.

## Format and execution notes

The standalone v3 file contains one `ngram` component (`Qwen4ExpNgramTable`,
`qwen4_exp_ngram`). Its `ngram/table` binding selects the complete contiguous little-endian BF16
tensor (the reference writer names it `weight/000000`). The binding determines the tensor ID.
The component describes geometry and addressing, without a unique link to one main-artifact UUID.
The loader checks vocabulary, EOS, order, heads, padded rows, width, three multipliers, 16 vocabulary
sizes and 16 offsets against the main model. The main model supplies the lookup controls.
The 128 NF4 shards of the target model and the single external object span the same logical rows.

The main and external readers own separate directories. Only the external reader resolves its object.
The host loader reads 16 MiB pieces into a 2 MiB aligned pageable allocation with a transparent
huge page hint. Each head copies BF16 bits directly to the existing upload buffer. No external
table bytes enter the device weight plan. Explicit disk/device and multi-rank placement are unsupported.
Auto selects host and a failed budget check is fatal. Prefix state is instance-local and the prefill
cost signature incorporates the external row digest. Start a fresh instance to change tables.

Reference implementation and attribution to Valeriy Selitskiy and the NInfer-all contributors:
[BF16 conversion](https://github.com/iamwavecut/ninfer-all/commit/4c1ea69f3505b42499488bc928ff8390e3513593),
[table compatibility](https://github.com/iamwavecut/ninfer-all/commit/504fa8a25a8cf713d5d7cf3680311fdd02a0817c),
[component descriptor](https://github.com/iamwavecut/ninfer-all/blob/c7d90df07f5df7817d3eabf58134547d4381ebd0/src/models/qwen4_exp/ngram_component.cpp).
This integration uses Volta's own host and inference code. The published table credits
Qwen, ISTA-DASLab and WaveCut. See the table repository's LICENSE and NOTICE.
