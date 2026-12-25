<!-- area: files -->
### Security

- **A crafted file's enum datatype can no longer overflow the stack.** An enum
  over an integer base wider than eight bytes wrote past the eight-byte buffer
  that `hdf5-metno` read each member value into (RUSTSEC-2026-0719, CVSS 7.8);
  the vendored copy of the crate now refuses such a base before reading it.
