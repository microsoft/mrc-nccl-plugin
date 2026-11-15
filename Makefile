# Plugins built by `make` / `make all`. Each plugin can also be built on its
# own, e.g. `make net`, `make tuner` or `make gin`, or by overriding PLUGINS,
# e.g. `make PLUGINS=tuner`.
PLUGINS ?= net tuner gin

# TARGET is kept for backward compatibility with older build scripts.
TARGET ?= libnccl-net-mrc.so
NET_TARGET ?= $(TARGET)
TUNER_TARGET ?= libnccl-tuner-mrc.so
GIN_TARGET ?= libnccl-gin-mrc.so

all: $(PLUGINS)

net:
	$(MAKE) -C net OUTPUT=$(abspath $(NET_TARGET))

tuner:
	$(MAKE) -C tuner OUTPUT=$(abspath $(TUNER_TARGET))

# Needs the open-source DOCA GPUNetIO (DOCA_HOME) and an NCCL_HOME built with GIN_MRC=1 against it.
gin:
	$(MAKE) -C net gin GIN_OUTPUT=$(abspath $(GIN_TARGET))

gin-test:
	$(MAKE) -C net gin-test

clean: clean-net clean-tuner

clean-net:
	$(MAKE) -C net OUTPUT=$(abspath $(NET_TARGET)) GIN_OUTPUT=$(abspath $(GIN_TARGET)) clean

clean-tuner:
	$(MAKE) -C tuner OUTPUT=$(abspath $(TUNER_TARGET)) clean

test: net
	$(MAKE) -C tests PLUGIN=$(abspath $(NET_TARGET)) test

# Build the host-side tuner test drivers (no CUDA/NCCL required).
test-tuner:
	$(MAKE) -C tuner test

.PHONY: all net tuner gin gin-test clean clean-net clean-tuner test test-tuner
