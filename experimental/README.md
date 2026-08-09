# experimental

Code kept for reference, not part of the released model.

`train_v01_unverified/` holds earlier training scripts for a segmentation head and a
DINO-to-fusion-embedding projector. Those heads are not released here and their numbers
were produced by an evaluation path that was later replaced by the audited revisitop
harness used in `REPRODUCE.md`. Treat any figure produced by this code as unverified
until it has been re-measured under that harness.

The released retrieval head is trained by the Phase 3a pipeline described in
[`REPRODUCE.md`](../REPRODUCE.md).
