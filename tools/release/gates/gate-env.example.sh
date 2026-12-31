# shellcheck shell=bash disable=SC2034  # sourced by the legs, which use these
# gate-env.example.sh: what gate 7's and gate 8's legs source as gate-env.sh (ship your copy with
# gate.sh's GATE_FILES). It names the GPU host's own toolchain and files; RD is the leg's
# directory. Every value below is an example for a host with CUDA 13 under /usr/local/cuda and
# a 24 GB card of architecture sm_120.
export PATH=/usr/local/cuda/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda/lib64
ARCH=-arch=sm_120                               # nvcc's architecture flags for the card
CU=(CC=gcc CUDA=1 CUDA_HOME=/usr/local/cuda "CUDA_ARCH_FLAGS=$ARCH")   # make variables, CUDA
VK=(CC=gcc VULKAN=1)                            # make variables, Vulkan (GLSLC=, VK_HEADERS=, ...)
NVICD=/etc/vulkan/icd.d/nvidia_icd.json         # the card's Vulkan ICD
PY=python3                                      # gate 8: a python with tools/bench_serve.py's needs
J=$(nproc)                                      # make -j
GATE_MODELS_DIR=$RD/models                      # the GGUF files of greedy-models.txt, cuda-leg.sh's
                                                # models, mla-tiny.gguf
LLAMA_SERVER=$HOME/llama.cpp/build/bin/llama-server   # llama.cpp built for CUDA and Vulkan
LLAMA_BUILD="v1.1.1, commit <sha>, CUDA 13.0"   # what that is, for gate 8's config table
GATE8_MODEL=$GATE_MODELS_DIR/Qwen3-4B-Q8_0.gguf       # the agent benchmark's model
GATE8_VLLM=$RD/vllm                             # vLLM's benchmark library (bench_serve.py --vllm)
# pin <cpus> <command...>: run a part on that many CPUs with nothing else on them (taskset,
# numactl, a systemd scope); this example pins nothing.
pin() { shift; "$@"; }
