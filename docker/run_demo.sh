#!/usr/bin/env bash
# Default demo: validate the scoring programs on constructed cases and, when
# UGainS predictions are mounted at /predictions, score them as well.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
work="${OODIS_WORK:-$(mktemp -d)}"
labels="$work/labels"
predictions="${OODIS_PREDICTIONS:-/predictions}"

python "$here/prepare_labels.py" "${OODIS_LABELS_ZIP:-/data/fs_lost_found_instance.zip}" "$labels" || exit 1

result=PASS
python "$here/validate_evaluator.py" "$labels" "$work/validation" || result=FAIL
if compgen -G "$predictions/*_instanceIds_pred.txt" > /dev/null; then
    python "$here/score_predictions.py" "$predictions" "$labels" "$work/ugains" || result=FAIL
    scope="evaluator checks and UGainS on 100 FS L&F validation images"
else
    scope="evaluator checks only, no predictions mounted"
fi
echo "[demo] RESULT: $result ($scope; no number of the OoDIS paper is reproduced, its test labels are private)"
[ "$result" = PASS ]
