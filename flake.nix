{
  description = "Develop Python on Nix with uv";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
  };

  outputs =
    { nixpkgs, ... }:
    let
      inherit (nixpkgs) lib;
      forAllSystems = lib.genAttrs lib.systems.flakeExposed;
    in
    {
      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
        in
        {
          default = pkgs.mkShell {
            env = {
              LD_LIBRARY_PATH = with pkgs;lib.makeLibraryPath (pkgs.pythonManylinuxPackages.manylinux1 ++ [
                zstd
                stdenv.cc.cc.lib
                fontconfig
                freetype
                libx11
                glib # libglib-2.0.so.0
                libGL # libGL.so.1
                libxkbcommon # libxkbcommon.so.0
                dbus
                krb5
                libdrm
              ]);
            };
            buildInputs = with pkgs; [
              zstd
              stdenv.cc.cc.lib
              fontconfig
              libx11
              glib # libglib-2.0.so.0
              libGL # libGL.so.1
              libxkbcommon # libxkbcommon.so.0
            ];
            packages = [
              pkgs.python3
              pkgs.uv
            ];
            shellHook = ''
              unset PYTHONPATH
              uv sync
              . .venv/bin/activate
            '';
          };
        }
      );
    };
}
