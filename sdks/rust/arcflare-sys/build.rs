use std::path::PathBuf;

/// `root` 以下を再帰探索して `filename` を含む最初のディレクトリを返す。
/// 外部コマンドに依存しないため Windows / 最小 CI コンテナでも動作する。
fn find_lib_recursive(root: &PathBuf, filename: &str) -> Option<PathBuf> {
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.file_name().map(|n| n == filename).unwrap_or(false) {
                return path.parent().map(|p| p.to_path_buf());
            }
        }
    }
    None
}

fn main() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let vendored_c_sdk = manifest.join("vendor/sdks/c");
    let c_sdk = if vendored_c_sdk.exists() {
        vendored_c_sdk
    } else {
        manifest.join("../../c")
    };

    // 1. cmake で libarcflare_c.a をビルド
    let mut cfg = cmake::Config::new(&c_sdk);
    cfg.define("CMAKE_BUILD_TYPE", "Release")
        .define("ARCFLARE_C_BUILD_TESTS", "OFF")
        .build_target("arcflare_c");
    if let Ok(march) = std::env::var("ARCFLARE_MARCH") {
        if !march.is_empty() {
            cfg.define("ARCFLARE_MARCH", march);
        }
    }
    let dst = cfg.build();

    // cmake crate が生成する成果物パスを探索して rustc-link-search を設定
    // cmake crate は通常 $OUT_DIR/build/ 以下に生成するが、
    // プロジェクト構造によっては build/ 直下にある場合もある
    let search_dirs = [
        dst.join("build"),
        dst.join("build").join("Release"),
        dst.join("lib"),
        dst.join("lib64"),
        dst.clone(),
    ];

    let mut found = false;
    for dir in &search_dirs {
        if dir.join("libarcflare_c.a").exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            found = true;
            break;
        }
    }

    if !found {
        // フォールバック: std::fs による再帰探索 (外部コマンド非依存)
        if let Some(lib_dir) = find_lib_recursive(&dst, "libarcflare_c.a") {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
        } else {
            // 最終フォールバック: 既存の _build/ ディレクトリ
            let prebuilt = c_sdk.join("_build");
            if prebuilt.join("libarcflare_c.a").exists() {
                println!("cargo:rustc-link-search=native={}", prebuilt.display());
            } else {
                panic!(
                    "libarcflare_c.a not found. Searched: {:?} and {:?}",
                    search_dirs, prebuilt
                );
            }
        }
    }

    println!("cargo:rustc-link-lib=static=arcflare_c");
    println!("cargo:rustc-link-lib=stdc++");

    // OpenMP: C library is compiled with clang/libomp, so always link libomp.
    // libomp provides __kmpc_* symbols on both Linux and macOS.
    println!("cargo:rustc-link-lib=omp");
    // Also add LLVM libomp search path on Linux
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() != "macos" {
        let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_else(|_| "x86_64".to_string());
        let lib_suffix = match arch.as_str() {
            "aarch64" => "aarch64-linux-gnu",
            "riscv64" => "riscv64-linux-gnu",
            _ => "x86_64-linux-gnu",
        };
        let arch_lib = format!("/usr/lib/{}", lib_suffix);
        // Try common LLVM libomp locations
        for dir in &[
            arch_lib.as_str(),
            "/usr/lib/llvm-23/lib",
            "/usr/lib/llvm-22/lib",
            "/usr/lib/llvm-21/lib",
            "/usr/lib/llvm-20/lib",
            "/usr/lib/llvm-19/lib",
            "/usr/lib/llvm-18/lib",
        ] {
            let p = std::path::Path::new(dir);
            if p.join("libomp.so").exists() || p.join("libomp.a").exists() {
                println!("cargo:rustc-link-search=native={}", dir);
                break;
            }
        }
    }

    // 2. bindgen で bindings.rs を生成
    let bindings = bindgen::Builder::default()
        .header(c_sdk.join("include/arcflare_c.h").to_str().unwrap())
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Unable to generate bindings");

    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out.join("bindings.rs"))
        .expect("Couldn't write bindings");

    // ヘッダー変更時に再ビルドするよう通知
    println!(
        "cargo:rerun-if-changed={}",
        c_sdk.join("include/arcflare_c.h").display()
    );
    println!("cargo:rerun-if-changed=build.rs");
}
