# CI / hygiene gates, scratch-only (/tmp) builds, and release packaging entrypoints.
# `make gpl-tts-check` remains the default CI entrypoint.
PYTHON ?= python3
OUT ?= /tmp/eureka-engine-build
EC_JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

.PHONY: gpl-tts-check check-hygiene test-host build-vulkan build-creative-cuda build-creative-vulkan build-gpu build-linux-bundle package-linux package-macos verify

gpl-tts-check:
	$(PYTHON) tools/check_no_gpl_tts.py

check-hygiene: gpl-tts-check
	$(PYTHON) tools/formats.py check
	bash tools/step2a_neutral_check.sh

test-host:
	@cc="$${CC:-}"; \
	if [ -z "$$cc" ]; then \
	  for cand in clang-18 clang gcc; do \
	    if command -v "$$cand" >/dev/null 2>&1; then cc="$$cand"; break; fi; \
	  done; \
	fi; \
	CC="$$cc" bash tests/inference/run-host.sh

build-vulkan:
	SRC="$(CURDIR)" OUT="$(OUT)/vulkan" bash backends/vulkan/build.sh

build-creative-cuda:
	EC_BACKEND=cuda EC_JOBS="$(EC_JOBS)" bash creative/build.sh "$(OUT)/creative-cuda"

build-creative-vulkan:
	EC_BACKEND=vulkan EC_JOBS="$(EC_JOBS)" bash creative/build.sh "$(OUT)/creative-vulkan"

build-gpu:
	LLB_BEND="$(CURDIR)" LLB_OUT="$(OUT)/gpu" bash build.sh

build-linux-bundle:
	OUT="$(OUT)/bundle" bash backends/linux/build.sh

package-linux:
	OUT="$(OUT)/dist-linux" bash release/package.sh

package-macos:
	OUT="$(OUT)/dist-macos" bash release/package.sh

verify: check-hygiene test-host
