# ==============================================================================
# rv-sparse Build System
# ==============================================================================

# NOTE:
# This Makefile builds and tests the complete public API path:
#
#   Public API
#   Dispatch layer
#   Internal wrappers
#   Raw pointer kernels
#
# If you want to test an isolated backend or experimental kernel directly,
# create a separate benchmark or test file instead of editing this Makefile.

# ------------------------------------------------------------------------------
# Build Configuration
# ------------------------------------------------------------------------------

TARGET_ARCH ?= native
BUILD_TYPE  ?= release

OPENMP   ?= 0
VALGRIND ?= 0

# ------------------------------------------------------------------------------
# Directories
# ------------------------------------------------------------------------------

SRC_DIR     := src
INC_DIR     := include
OBJ_DIR     := obj
BIN_DIR     := bin
TEST_DIR    := tests
EXAMPLE_DIR := examples
LIB_DIR     := lib

TOOLS_DIR    := tools
TOOLS_SRC_DIR    := $(TOOLS_DIR)/src
TOOLS_INC_DIR    := $(TOOLS_DIR)/include

# ------------------------------------------------------------------------------
# Toolchain & Architecture Flags Selection
# ------------------------------------------------------------------------------

ifeq ($(TARGET_ARCH), riscv)
    CC := riscv64-linux-gnu-gcc
    AR := riscv64-linux-gnu-ar
    # AR := riscv64-linux-gnu-gcc-ar

    ARCH_FLAGS := -march=rv64gcv -mabi=lp64d -static
    EXEC_WRAPPER := qemu-riscv64-static -cpu rv64,v=true

    $(info ---> Target Architecture: RISC-V)
else
    CC := gcc
    AR := ar

    ifeq ($(VALGRIND),1)
        ARCH_FLAGS := -march=x86-64-v2
        $(info ---> Target Architecture: x86-64 (Valgrind))
    else
        ARCH_FLAGS := -march=native
        $(info ---> Target Architecture: Native Host)
    endif

    EXEC_WRAPPER :=
endif

# ------------------------------------------------------------------------------
# Compiler and Linker Flags
# ------------------------------------------------------------------------------

CFLAGS := -Wall -Wextra -Wpedantic -std=c11 -I$(INC_DIR) -I$(TOOLS_INC_DIR) $(ARCH_FLAGS)
LDFLAGS :=
LDLIBS := -lm

ifeq ($(BUILD_TYPE), debug)
    CFLAGS += -g -O0 -DDEBUG
    $(info ---> Build Type: DEBUG)
else
    CFLAGS += -O3 -flto
    LDFLAGS += -flto
    $(info ---> Build Type: RELEASE)
endif

ifeq ($(OPENMP),1)
	CFLAGS  += -fopenmp
	LDLIBS  += -fopenmp
endif

# ------------------------------------------------------------------------------
# Source Files
# ------------------------------------------------------------------------------

# Exclude legacy standalone prototype because it may contain its own main().
EXCLUDED_SRCS := \
	$(SRC_DIR)/matmul/AxBRowIP.c

# Vector kernels require the RISC-V V extension.
# Exclude them when the selected -march does not enable V.

SPGEMM_DIR := $(SRC_DIR)/kernels/spgemm

VECTOR_SRCS := \
	$(SPGEMM_DIR)/accum_rvv_f32.c \
	$(SPGEMM_DIR)/accum_contig_f32.c \
	$(SPGEMM_DIR)/accum_adaptive_f32.c \
	$(SPGEMM_DIR)/accum_vla_m1_f32.c \
	$(SPGEMM_DIR)/accum_vla_m2_f32.c \
	$(SPGEMM_DIR)/accum_vla_m4_f32.c \
	$(SPGEMM_DIR)/accum_window_rvv_f32.c \
	$(SPGEMM_DIR)/accum_window_asm_f32.c \
	$(SRC_DIR)/kernels/level2/csr_rvv_f32.c \
	$(SRC_DIR)/kernels/level2/spmm_pair_rvv_f32.c \
	$(SRC_DIR)/kernels/level2/csr_rvv_f64.c

# Check only the RISC-V ISA string so unrelated flags cannot match "v".
MARCH_HAS_V := $(shell printf '%s' '$(ARCH_FLAGS)' | \
	grep -qE '(^|[[:space:]])-march=rv[0-9]+[a-z0-9_]*v' && echo yes)

ifneq ($(MARCH_HAS_V),yes)
EXCLUDED_SRCS += $(VECTOR_SRCS)
$(info ---> vector kernels excluded: V extension not enabled)
else
$(info ---> vector kernels included)
endif

# Keep the dispatcher and scalar fallback free of V instructions. Vector
# objects use the requested ISA in isolation; disable cross-ISA LTO.
ifeq ($(MARCH_HAS_V),yes)
CFLAGS += -DRVSP_HAVE_RVV=1
SCALAR_ARCH_FLAGS ?= -march=rv64gc -mabi=lp64d
BASE_CFLAGS = $(filter-out -march=% -mabi=% -flto,$(CFLAGS)) $(SCALAR_ARCH_FLAGS) -fno-lto
VECTOR_CFLAGS = $(filter-out -flto,$(CFLAGS)) -fno-lto
LDFLAGS := $(filter-out -flto,$(LDFLAGS)) -fno-lto
else
BASE_CFLAGS = $(CFLAGS) -DRVSP_HAVE_RVV=0
endif

SRCS_ALL := $(shell find $(SRC_DIR) -name '*.c')
SRCS := $(filter-out $(EXCLUDED_SRCS),$(SRCS_ALL))

OBJS := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(SRCS))
VECTOR_OBJS := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(VECTOR_SRCS))
LEGACY_OBJS := $(filter $(OBJ_DIR)/kernels/spgemm/legacy/%,$(OBJS))
LEGACY_CFLAGS := -Wno-unused-function

STATIC_LIB := $(LIB_DIR)/librvsparse.a

# ------------------------------------------------------------------------------
# Tool Sources
# ------------------------------------------------------------------------------

TOOLS_SRCS := $(shell find $(TOOLS_SRC_DIR) -name '*.c')
TOOLS_OBJS := $(patsubst $(TOOLS_SRC_DIR)/%.c,$(OBJ_DIR)/tools/%.o,$(TOOLS_SRCS))

# ------------------------------------------------------------------------------
# Test Files
# ------------------------------------------------------------------------------

TEST_SRCS := $(wildcard $(TEST_DIR)/*.c)
TEST_BINS := $(patsubst $(TEST_DIR)/%.c,$(BIN_DIR)/test/%,$(TEST_SRCS))

# ------------------------------------------------------------------------------
# Example Files
# ------------------------------------------------------------------------------

# Only build examples that are currently supported by the implemented API.
# Keep future or experimental examples out of this list until their backend exists.
# EXAMPLE_SRCS := \
# 	$(EXAMPLE_DIR)/spgemm_csr_f32.c
EXAMPLE_SRCS := $(shell find $(EXAMPLE_DIR) -name '*.c')
EXAMPLE_BINS := $(patsubst $(EXAMPLE_DIR)/%.c,$(BIN_DIR)/examples/%,$(EXAMPLE_SRCS))
#

# ------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------

.PHONY: all dirs clean test check examples run-examples print-config FORCE
.PHONY: bench

all: dirs $(STATIC_LIB) $(TOOLS_OBJS) $(TEST_BINS) $(EXAMPLE_BINS)

dirs:
	@mkdir -p $(OBJ_DIR) $(BIN_DIR) $(LIB_DIR)
	@mkdir -p $(BIN_DIR)/test
	@mkdir -p $(BIN_DIR)/examples
	@mkdir -p $(BIN_DIR)/bench
	@mkdir -p $(dir $(OBJS))
	@mkdir -p $(dir $(TOOLS_OBJS))

CONFIG_STAMP := $(OBJ_DIR)/.config
FORCE:

# Rebuild after changing compiler, ISA, optimization, tuning or OpenMP flags.
$(CONFIG_STAMP): FORCE Makefile | dirs
	@printf '%s\n' '$(CC)|$(AR)|$(BASE_CFLAGS)|$(VECTOR_CFLAGS)|$(LEGACY_CFLAGS)|$(LDFLAGS)|$(LDLIBS)|$(SRCS)' > $@.tmp
	@cmp -s $@.tmp $@ || cp $@.tmp $@
	@rm -f $@.tmp

$(STATIC_LIB): $(OBJS)
	@echo "  AR      $@"
	@$(AR) rcs $@ $^

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c $(CONFIG_STAMP) | dirs
	@echo "  CC      $<"
	@$(CC) $(BASE_CFLAGS) -MMD -MP -c $< -o $@

$(VECTOR_OBJS): private BASE_CFLAGS = $(VECTOR_CFLAGS)
$(LEGACY_OBJS): private BASE_CFLAGS += $(LEGACY_CFLAGS)

$(OBJ_DIR)/tools/%.o: $(TOOLS_SRC_DIR)/%.c $(CONFIG_STAMP) | dirs
	@echo "  CC      $<"
	@$(CC) $(BASE_CFLAGS) -MMD -MP -c $< -o $@

$(BIN_DIR)/test/%: $(TEST_DIR)/%.c $(STATIC_LIB) $(TOOLS_OBJS) | dirs
	@echo "  CCLD    $@"
	@$(CC) $(BASE_CFLAGS) -MMD -MP $< $(TOOLS_OBJS) -L$(LIB_DIR) -lrvsparse $(LDFLAGS) $(LDLIBS) -o $@

$(BIN_DIR)/examples/%: $(EXAMPLE_DIR)/%.c $(STATIC_LIB) $(TOOLS_OBJS) | dirs
	@echo "  CCLD    $@"
	@$(CC) $(BASE_CFLAGS) -MMD -MP $< $(TOOLS_OBJS) -L$(LIB_DIR) -lrvsparse $(LDFLAGS) $(LDLIBS) -o $@

-include $(OBJS:.o=.d) $(TOOLS_OBJS:.o=.d) $(TEST_BINS:=.d) $(EXAMPLE_BINS:=.d)

test: all
	@echo ""
	@echo "--- Running Tests ---"
	@for test_bin in $(TEST_BINS); do \
		echo "Executing $$test_bin..."; \
		$(EXEC_WRAPPER) ./$$test_bin; status=$$?; \
		if test $$status -eq 77; then echo "Skipped: $$test_bin"; \
		elif test $$status -ne 0; then exit $$status; fi; \
	done
	@echo "--- All Tests Passed ---"
	@echo ""

check: test

bench: $(BIN_DIR)/bench/spgemm_bench $(BIN_DIR)/bench/formats_bench $(BIN_DIR)/bench/rowpair_bench

$(BIN_DIR)/bench/spgemm_bench: bench/spgemm_bench.c bench/consume.h $(STATIC_LIB) | dirs
	@$(CC) $(BASE_CFLAGS) $< -L$(LIB_DIR) -lrvsparse $(LDFLAGS) $(LDLIBS) -o $@

$(BIN_DIR)/bench/formats_bench: bench/formats_bench.c bench/consume.h $(STATIC_LIB) | dirs
	@$(CC) $(BASE_CFLAGS) $< -L$(LIB_DIR) -lrvsparse $(LDFLAGS) $(LDLIBS) -o $@

$(BIN_DIR)/bench/rowpair_bench: bench/rowpair_bench.c bench/consume.h $(STATIC_LIB) | dirs
	@$(CC) $(BASE_CFLAGS) $< -L$(LIB_DIR) -lrvsparse $(LDFLAGS) $(LDLIBS) -o $@

examples: all

run-examples: all
	@echo ""
	@echo "--- Running Examples ---"
	@for example_bin in $(EXAMPLE_BINS); do \
		echo "Executing $$example_bin..."; \
		$(EXEC_WRAPPER) ./$$example_bin || exit 1; \
	done
	@echo "--- All Examples Finished ---"
	@echo ""

print-config:
	@echo "TARGET_ARCH  = $(TARGET_ARCH)"
	@echo "BUILD_TYPE   = $(BUILD_TYPE)"
	@echo "CC           = $(CC)"
	@echo "AR           = $(AR)"
	@echo "CFLAGS       = $(CFLAGS)"
	@echo "LDFLAGS      = $(LDFLAGS)"
	@echo "LDLIBS       = $(LDLIBS)"
	@echo "SRCS         = $(SRCS)"
	@echo "TOOLS_SRCS   = $(TOOLS_SRCS)"
	@echo "TOOLS_OBJS   = $(TOOLS_OBJS)"
	@echo "TEST_SRCS    = $(TEST_SRCS)"
	@echo "EXAMPLE_SRCS = $(EXAMPLE_SRCS)"

clean:
	@echo "  CLEAN   $(OBJ_DIR) $(BIN_DIR) $(LIB_DIR)"
	@rm -rf $(OBJ_DIR) $(BIN_DIR) $(LIB_DIR)
