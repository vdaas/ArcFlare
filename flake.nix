{
  description = "ArcFlare: high-performance C++23 SIMD quantized graph ANN search library and CLI";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      overlays.default = final: _prev: {
        arcflare = final.callPackage ./nix/package.nix { src = self; };
      };

      packages = forAllSystems (pkgs: {
        arcflare = pkgs.callPackage ./nix/package.nix { src = self; };
        default = pkgs.callPackage ./nix/package.nix { src = self; };
      });

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.cmake
            pkgs.ninja
            pkgs.pkg-config
            pkgs.hdf5
            pkgs.go
            pkgs.rustc
            pkgs.cargo
            pkgs.python3
            pkgs.ruff
          ];
        };
      });
    };
}
