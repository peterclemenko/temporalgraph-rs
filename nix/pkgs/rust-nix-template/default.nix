{
  lib,
  rustPlatform,
}:

rustPlatform.buildRustPackage rec {
  pname = "rust-nix-template";
  version = "0.1.1";

  # Point to the source root
  src = ../../..;

  cargoHash = "sha256-GVi/U4UjM5j8PHz49RFVIIADyRKQKS01WL0RTlvI/ts=";

  meta = {
    description = "A simple Rust project using Nix";
    homepage = "https://github.com/Ghost-Nix-Syndicate/rust-nix-template";
    license = with lib.licenses; [
      mit
      asl20
    ];
    platforms = lib.platforms.unix;
  };
}
