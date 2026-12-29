#!/usr/bin/env bash
# mujoco-characters-g1-checkpoints: nothing to build. The checkpoints are not in the repository:
# `python -m g1train.checkpoints stage` copies them from the training run folders into an install
# tree, checking each against its pinned sha256, and the bundle is packed from that tree with
# `cvcpkg pack ... --from-prefix`, which does not run this script. A build that reaches it would
# pack a bundle without them, so it stops here unless they are already in the install tree.
set -euo pipefail

: "${CVC_INSTALL_DIR:?CVC_INSTALL_DIR must be set}"
d="${CVC_INSTALL_DIR}/share/mujoco-characters-g1-checkpoints"
for f in rough-v1/ckpt_1200.pt arms-v1/ckpt_350.pt getup-v1/ckpt_1700.pt SHA256SUMS; do
  if [ ! -s "${d}/${f}" ]; then
    echo "mujoco-characters-g1-checkpoints: ${d}/${f} is missing. Stage the checkpoints with" >&2
    echo "  python -m g1train.checkpoints stage --runs <run folders> --prefix <tree>" >&2
    echo "and pack that tree with cvcpkg pack ... --from-prefix <tree> --platform any." >&2
    exit 1
  fi
done
