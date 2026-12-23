{
  lib,
  stdenv,
  cmake,
  ninja,
  pkg-config,
  hdf5,
  src ? ./..,
}:

stdenv.mkDerivation {
  pname = "arcflare";
  version = "0.1.0";

  inherit src;

  nativeBuildInputs = [
    cmake
    ninja
    pkg-config
  ];

  buildInputs = [
    hdf5
  ];

  cmakeFlags =
    [
      (lib.cmakeBool "ARCFLARE_BUILD_C_API" true)
      (lib.cmakeBool "ARCFLARE_BUILD_CLI" true)
      (lib.cmakeBool "ARCFLARE_BUILD_TESTS" false)
    ]
    ++ lib.optionals stdenv.hostPlatform.isx86_64 [
      (lib.cmakeFeature "ARCFLARE_MARCH" "x86-64-v3")
    ];

  meta = {
    description = "High-performance C++23 SIMD quantized graph ANN search library, C API, and CLI";
    homepage = "https://github.com/vdaas/ArcFlare";
    license = lib.licenses.asl20;
    platforms = lib.platforms.linux;
    mainProgram = "arcflare";
  };
}
