{ inputs, ... }:
{
  perSystem = { config, self', pkgs, lib, ... }: {
    devShells.default = pkgs.mkShell {
      name = "temporalgraph-rs-shell";
      inputsFrom = [
        self'.devShells.rust
        config.pre-commit.devShell # See ./nix/modules/pre-commit.nix
      ];
      packages = (with pkgs; [
        just
        nixd # Nix language server
        bacon
        cmake
        pkg-config
        rustup
        openssl
        zlib
        protobuf
      ]) ++ lib.optionals pkgs.stdenv.isLinux [
        pkgs.podman
      ] ++ lib.optionals (pkgs ? dgraph) [
        pkgs.dgraph
      ] ++ lib.optionals (pkgs ? neo4j) [
        pkgs.neo4j
      ];
      env = {
        CONTAINERS_REGISTRIES_CONF = "${toString ../..}/config/containers-registries.conf";
      };
    };
  };
}
