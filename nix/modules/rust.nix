{ inputs, ... }:
{
  imports = [
    inputs.rust-flake.flakeModules.default
    inputs.rust-flake.flakeModules.nixpkgs
  ];
  perSystem = { config, pkgs, lib, ... }:
    let
      craneLib = config.rust-project.crane-lib;
      fixtureFilter = path: _type:
        builtins.match ".*\\.(ron|cypher|dql)$" path != null;
      workspaceSrc = lib.cleanSourceWith {
        src = ../../.;
        filter = path: type:
          (fixtureFilter path type) || (craneLib.filterCargoSources path type);
      };
      commonArgs = {
        src = workspaceSrc;
        strictDeps = true;
        pname = "temporalgraph-server";
        version = "0.1.0";
        nativeBuildInputs = with pkgs; [
          pkg-config
          cmake
          protobuf
        ];
        buildInputs = with pkgs; [
          openssl
          zlib
        ] ++ lib.optionals pkgs.stdenv.isDarwin [
          pkgs.apple-sdk
        ];
      };
      mkServerPkg = name: features:
        craneLib.buildPackage (commonArgs // {
          pname = name;
          cargoExtraArgs = "-p temporalgraph-server --no-default-features --features ${features}";
          doCheck = false;
        });
    in
    {
      rust-project.src = workspaceSrc;

      rust-project.crates = {
        temporalgraph-events.crane.args = {
          inherit (commonArgs) nativeBuildInputs buildInputs;
        };
        temporalgraph-server.crane.args = {
          inherit (commonArgs) nativeBuildInputs buildInputs;
        };
      };

      packages = {
        default = mkServerPkg "temporalgraph-server" "rest,mcp-stdio";
        server-grafeo = mkServerPkg "temporalgraph-server-grafeo" "grafeo,rest,mcp-stdio,mcp-http";
        server-neo4j = mkServerPkg "temporalgraph-server-neo4j" "neo4j,rest,mcp-stdio,mcp-http";
        server-falkordb = mkServerPkg "temporalgraph-server-falkordb" "falkordb,rest,mcp-stdio,mcp-http";
        server-dgraph = mkServerPkg "temporalgraph-server-dgraph" "dgraph,rest,mcp-stdio,mcp-http";
        server-all = mkServerPkg "temporalgraph-server-all" "all-backends,rest,mcp-stdio,mcp-http";
      };
    };
}
