# CI / hygiene gates, scratch-only (/tmp) builds, and release packaging entrypoints.
# `make gpl-tts-check` remains the default CI entrypoint.
PYTHON ?= python3
OUT ?= /tmp/eureka-engine-build
EC_JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

.PHONY: gpl-tts-check check-hygiene test-host build-vulkan build-creative-cuda build-creative-vulkan build-gpu build-linux-bundle package-linux package-macos build-eureka-cli test-eureka-cli build-tray build-platform sync-webgpu-app test-platform verify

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

build-eureka-cli:
	CARGO_TARGET_DIR="$(OUT)/cargo-target" cargo build --release --manifest-path cli/eureka/Cargo.toml

test-eureka-cli:
	CARGO_TARGET_DIR="$(OUT)/cargo-target" cargo test --manifest-path cli/eureka/Cargo.toml

build-tray:
	OUT="$(OUT)/linux-tray" bash apps/linux/build.sh

build-platform: build-eureka-cli build-tray

BEND_APP_DIR ?= /home/omen/worktrees/eureka-app-v2
sync-webgpu-app:
	cd "$(BEND_APP_DIR)" && node scripts/build-webgpu.mjs --hf --out "$(OUT)/bend-app-webgpu"
	rm -rf "$(CURDIR)/web/app" && cp -a "$(OUT)/bend-app-webgpu" "$(CURDIR)/web/app"

test-platform: test-eureka-cli build-platform
	$(PYTHON) tests/platform/test_eureka_platform.py --eureka "$(OUT)/cargo-target/release/eureka" --tray "$(OUT)/linux-tray/eureka-tray" --web "$(CURDIR)/web"

verify: check-hygiene test-host
