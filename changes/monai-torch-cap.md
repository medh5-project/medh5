<!-- area: torch -->
### Fixed

- **`pip install "medh5[monai]"` installs a PyTorch that MONAI imports with.**
  The extra now asks for PyTorch below 2.16. That release removed
  `torch.jit.interface`, which MONAI 1.6.2, the newest, uses when it is
  imported, so a fresh install failed at `import monai`. The `torch` extra
  is unchanged: `medh5.torch` works with 2.16.
