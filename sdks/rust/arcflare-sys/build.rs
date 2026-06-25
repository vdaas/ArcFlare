use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let c_sdk = manifest.join("../../c");

    // 1. cmake で libarcflare_c.a をビルド
    let dst = cmake::Config::new(&c_sdk)
        .define("CMAKE_BUILD_TYPE", "Release")
        .define("ARCFLARE_C_BUILD_TESTS", "OFF")
        .build_target("arcflare_c")
        .build();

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
        // フォールバック: cmake が生成したビルドディレクトリ全体を再帰探索
        let output = std::process::Command::new("find")
            .args([dst.to_str().unwrap(), "-name", "libarcflare_c.a"])
            .output()
            .expect("find command failed");
        let found_path = String::from_utf8_lossy(&output.stdout);
        let found_path = found_path.trim();
        if !found_path.is_empty() {
            let lib_dir = PathBuf::from(found_path)
                .parent()
                .unwrap()
                .to_path_buf();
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

    // OpenMP (Linux: gomp, macOS: omp)
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=omp");
    } else {
        println!("cargo:rustc-link-lib=gomp");
    }

    // 2. bindgen で bindings.rs を生成
    let bindings = bindgen::Builder::default()
        .header(
            c_sdk
                .join("include/arcflare_c.h")
                .to_str()
                .unwrap(),
        )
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
