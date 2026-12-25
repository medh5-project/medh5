# Local changes to hdf5-metno

This directory is `hdf5-metno` 0.15.1 as crates.io publishes it, the high-level
HDF5 bindings, with the change below, marked `medh5:`. The workspace builds it
in place of the published crate (`[patch.crates-io]` in the root `Cargo.toml`),
so every wheel, the sdist and every standalone binary have it. A crate built
from crates.io (`cargo install medh5-cli`, or a crate that depends on `medh5`)
does not: a `[patch]` reaches only the workspace that declares it. Keep the
change when the crate is updated, until it is taken from an `hdf5-metno`
release that carries the fix (0.15.5 or later, which also requires a newer
`hdf5-metno-sys`, and so a newer bundled HDF5 — deferred to a later minor).

1. **Enum datatype width** (`src/hl/datatype.rs`, `Datatype::to_descriptor`).
   Reading an enum datatype copied each member's value into a `u64` with
   `H5Tget_member_value`, which writes as many bytes as the enum's integer base
   is wide. A base wider than 8 bytes, which a crafted file can declare, overran
   the `u64` on the stack (RUSTSEC-2026-0719, a stack buffer overflow, reachable
   from any typed read, `Debug` or `fill_value` of such a datatype). The base
   width is now checked before any member is read, and a width that is not 1, 2,
   4 or 8 bytes is refused with "Invalid size of integer datatype". This is the
   fix released in `hdf5-metno` 0.15.5, backported so the bundled HDF5 stays
   2.2.0. Verified by reading a file that carries such an enum: it crashes an
   unpatched reader and is refused with that error by the patched engine
   (`medh5 validate` and `info`). There is no planted-defect unit test for it,
   because h5py overruns its own fixed value buffer building such a datatype;
   the advisory is dispositioned in `SECURITY.md` and passed over by
   `cargo audit`.
