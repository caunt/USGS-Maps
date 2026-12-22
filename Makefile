CC ?= cc
PKGS = gdal geos proj libcurl json-c sqlite3 libarchive libmicrohttpd openssl libpng libjpeg fftw3f lapacke
CPPFLAGS = -D_GNU_SOURCE -Isrc $(shell pkg-config --cflags $(PKGS) | sed 's|-I/|-isystem /|g')
CFLAGS = -std=c17 -O3 -fopenmp -g -ffp-contract=off -fno-math-errno -fno-strict-aliasing -pthread \
         -Wall -Wextra -Werror -Wshadow -Wformat=2 -Wstrict-prototypes -Wmissing-prototypes \
         -Wwrite-strings -Wundef -Wpointer-arith -Wvla -Wno-unused-parameter
ifeq ($(shell uname -m),x86_64)
CFLAGS += -march=x86-64-v3
endif
LDLIBS = $(shell pkg-config --libs $(PKGS)) -lvl -lm -pthread
LDFLAGS = -fopenmp -Wl,-z,noexecstack,-z,relro,-z,now
SOURCES := $(wildcard src/*.c)
HEADERS := $(wildcard src/*.h)
ASSETS := src/web/index.html src/web/leaflet/leaflet.css src/web/leaflet/leaflet.js src/web/leaflet/LICENSE
OBJECTS := $(patsubst src/%.c,build/%.o,$(SOURCES)) build/assets.o
TESTS := $(wildcard tests/*.c)
FILES := $(HEADERS) $(SOURCES) $(TESTS)

.PHONY: all check lint format clean
all: usgs-maps

usgs-maps: $(OBJECTS)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@
	strip $@

build:
	mkdir -p $@

build/%.o: src/%.c $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

build/assets.o: $(ASSETS) | build
	cd src && ld -r -b binary $(patsubst src/%,%,$^) -o ../$@
	objcopy --rename-section .data=.rodata,alloc,load,readonly,data,contents $@

format:
	uncrustify -q -c .uncrustify.cfg -l C --no-backup --replace $(FILES)
	clang-format -i $(FILES)

lint:
	clang-format --dry-run --Werror $(FILES)
	@set -e; for f in $(FILES); do \
	    uncrustify -q -c .uncrustify.cfg -l C -f "$$f" | clang-format --assume-filename="$$f" | diff -u "$$f" -; \
	done
	clang-tidy --quiet $(SOURCES) $(TESTS) -- $(CPPFLAGS) $(CFLAGS)

build/test: $(filter-out src/main.c,$(SOURCES)) $(HEADERS) $(TESTS) build/assets.o
	$(CC) $(CPPFLAGS) $(CFLAGS) -O1 -fsanitize=address,undefined -fno-omit-frame-pointer \
		-fno-sanitize-recover=all $(filter-out %.h,$^) $(LDFLAGS) $(LDLIBS) -lcriterion -o $@

check: lint build/test
	./build/test --jobs 2

clean:
	rm -rf build usgs-maps
