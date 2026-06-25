ARCFLARE_ROOT := $(abspath ../../..)
C_SDK_ROOT    := $(abspath ../../c)
BUILD_DIR     := $(abspath _cbuild)
LIB_DIR       := $(abspath lib)

.PHONY: build test clean

$(LIB_DIR)/libarcflare_c.a:
	@mkdir -p $(LIB_DIR)
	cmake -S $(C_SDK_ROOT) -B $(BUILD_DIR) \
	      -DCMAKE_BUILD_TYPE=Release \
	      -DARCFLARE_C_BUILD_TESTS=OFF
	cmake --build $(BUILD_DIR) --target arcflare_c -j$$(nproc)
	cp $(BUILD_DIR)/libarcflare_c.a $(LIB_DIR)/

build: $(LIB_DIR)/libarcflare_c.a
	go build ./...

test: $(LIB_DIR)/libarcflare_c.a
	go test -v ./...

clean:
	rm -rf $(BUILD_DIR) $(LIB_DIR)
