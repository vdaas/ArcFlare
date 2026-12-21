# ArcFlare Examples

Runnable, fastest-path examples for ArcFlare across C++, Python, C, Go, and Rust.

## Python

```bash
pip install ./sdks/python
python3 examples/python/quickstart.py
python3 examples/python/hamming_binary.py
python3 examples/python/advanced_ood_dynamic.py
```

## C++

```bash
cmake -S examples/cpp -B examples/cpp/_build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
cmake --build examples/cpp/_build -j
./examples/cpp/_build/quickstart
./examples/cpp/_build/hamming_binary
./examples/cpp/_build/advanced_ood_dynamic
```

## C

```bash
cmake -S sdks/c -B sdks/c/_build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
cmake --build sdks/c/_build --target arcflare_c -j
clang -O3 -I sdks/c/include examples/c/quickstart.c sdks/c/_build/libarcflare_c.a -lstdc++ -lm -lomp -o /tmp/af_c_quickstart
/tmp/af_c_quickstart
clang -O3 -I sdks/c/include examples/c/hamming_binary.c sdks/c/_build/libarcflare_c.a -lstdc++ -lm -lomp -o /tmp/af_c_hamming
/tmp/af_c_hamming
```

## Go

```bash
make -C sdks/go/arcflare build
(cd examples/go/quickstart && go run .)
```

## Rust

```bash
cargo run --release --manifest-path examples/rust/quickstart/Cargo.toml
```
