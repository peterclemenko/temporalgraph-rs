{ pkgs ? import <nixpkgs> { } }:

{
  rust-nix-template = pkgs.callPackage ./nix/pkgs/rust-nix-template { };
}
