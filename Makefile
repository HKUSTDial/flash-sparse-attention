PYTHON := python

.PHONY: test style quality fixup modified_only_fixup

check_dirs := flash_sparse_attn docs tests

test:
	$(PYTHON) -m pytest tests

# Version Triton by its source tree, independently of FSA commits.
TRITON_DIR := csrc/triton
TRITON_TREE = $(shell git rev-parse --verify --short=12 HEAD:$(TRITON_DIR))
TRITON_DIRTY = $(shell git status --porcelain -- $(TRITON_DIR))
TRITON_SUFFIX = +fsa.$(or $(TRITON_TREE),$(error Missing Triton subtree in HEAD))$(if $(TRITON_DIRTY),.dirty)

triton_targets := triton-build triton-install triton triton-wheel
.PHONY: triton-deps $(triton_targets)

# Prefer an explicit prefix, then the compiler's default search paths, then Conda.
# Probe both the header and -lz: the runtime library alone is not sufficient.
ifneq ($(filter $(triton_targets),$(MAKECMDGOALS)),)
triton_system_zlib = $(shell printf '%s\n' 'int main(void) { return !zlibVersion(); }' | \
	$(CC) -include zlib.h -x c - -lz -o /dev/null 2>/dev/null && echo yes)
triton_zlib_root := $(strip $(ZLIB_ROOT))
ifeq ($(or $(triton_zlib_root),$(triton_system_zlib)),)
triton_zlib_root := $(or $(CONDA_PREFIX),$(error Install zlib1g-dev, zlib-devel or Conda zlib, or set ZLIB_ROOT))
endif

ifneq ($(triton_zlib_root),)
triton_zlib_root := $(abspath $(triton_zlib_root))
triton_zlib_dirs := lib lib64 lib/$(shell $(CC) -print-multiarch 2>/dev/null)
triton_zlib_lib := $(firstword $(foreach dir,$(triton_zlib_dirs),\
	$(wildcard $(addprefix $(triton_zlib_root)/$(dir)/,libz.so libz.dylib libz.a))))
ifeq ($(and $(wildcard $(triton_zlib_root)/include/zlib.h),$(triton_zlib_lib)),)
$(error Missing zlib.h or libz in $(triton_zlib_root). Install zlib development files or set ZLIB_ROOT)
endif
# CMake locates LLVM's ZLIB target; Ninja also links against -lz directly.
export TRITON_APPEND_CMAKE_ARGS LIBRARY_PATH
$(triton_targets): override TRITON_APPEND_CMAKE_ARGS := $(TRITON_APPEND_CMAKE_ARGS) \
	-DZLIB_ROOT=$(triton_zlib_root) -DZLIB_INCLUDE_DIR=$(triton_zlib_root)/include -DZLIB_LIBRARY_RELEASE=$(triton_zlib_lib)
$(triton_targets): override LIBRARY_PATH := $(dir $(triton_zlib_lib))$(if $(LIBRARY_PATH),:$(LIBRARY_PATH))
endif
endif

triton-deps:
	$(PYTHON) -m pip install -r $(TRITON_DIR)/python/requirements.txt

# Configure and compile in place without installing the Triton package.
triton-build: triton-deps
	cd $(TRITON_DIR) && TRITON_WHEEL_VERSION_SUFFIX=$(TRITON_SUFFIX) $(PYTHON) setup.py build_ext --inplace

# Editable installation also configures and builds Triton on first use.
triton-install: triton-deps
	TRITON_WHEEL_VERSION_SUFFIX=$(TRITON_SUFFIX) $(PYTHON) -m pip install \
		--no-build-isolation --no-deps -v -e ./$(TRITON_DIR)

# Incremental Ninja build after triton-build or triton-install.
triton:
	$(MAKE) -C $(TRITON_DIR) PYTHON="$(PYTHON)" all

# Keep wheel staging separate from the in-place CMake build.
triton-wheel: triton-deps
	$(if $(TRITON_DIRTY),$(error Commit changes in $(TRITON_DIR) before building a wheel))
	TRITON_BUILD_DIR="$(CURDIR)/build/triton-wheel" TRITON_WHEEL_VERSION_SUFFIX=$(TRITON_SUFFIX) \
		$(PYTHON) -m pip wheel --no-build-isolation --no-deps --wheel-dir dist/triton ./$(TRITON_DIR)

# Run ruff check/format on modified Python files only
modified_only_fixup:
	@current_branch=$$(git branch --show-current); \
	if [ "$$current_branch" = "main" ]; then \
		echo "On main branch, running 'style' target instead..."; \
		$(MAKE) style; \
	else \
		modified_py_files=$$(git diff --name-only main...HEAD -- . ':(exclude)$(TRITON_DIR)' | grep '\.py$$' || true); \
		if [ -n "$$modified_py_files" ]; then \
			echo "Checking/fixing files: $${modified_py_files}"; \
			$(PYTHON) -m ruff check $${modified_py_files} --fix; \
			$(PYTHON) -m ruff format $${modified_py_files}; \
		else \
			echo "No .py files were modified"; \
		fi; \
	fi

fixup: modified_only_fixup

# Run style fixes on the whole codebase
style:
	$(PYTHON) -m ruff check $(check_dirs) --fix
	$(PYTHON) -m ruff format $(check_dirs)

# Full quality gate: lint + format check + tests
quality:
	$(PYTHON) -m ruff check $(check_dirs)
	$(PYTHON) -m ruff format $(check_dirs) --check
	$(PYTHON) -m pytest tests

clean_dist:
	rm -rf dist/*

create_dist: clean_dist
	python setup.py sdist

upload_package: create_dist
	twine upload dist/*

