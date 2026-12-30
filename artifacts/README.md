# Optional resume archive

The notebook can run from scratch without a checkpoint. To reuse an earlier run, place its `work.zip` in the Colab working directory before selecting **Run all**. The first cell restores the contents under `work/cfg_final/`.

The local project copy keeps its completed run at `artifacts/work.zip` (about 110 MiB). This file stays outside Git. To distribute the cache with a published repository, attach it as a release asset. Use only a trusted archive from this project or one exported from your own run.
