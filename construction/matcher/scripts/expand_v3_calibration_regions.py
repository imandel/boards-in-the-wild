"""Pick the regions needed for development calibration: every region holding a
development-labelled pair or a photo-labelled location, plus a seeded random sample of other
regions (for the rule's corpus-wide accept rate; that sample carries no labels)."""
import hashlib
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_calibration import load_dev_labels

registrations, frozen_inputs, dev_dir, output, sample = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
labels, photo_labels = load_dev_labels(frozen_inputs, dev_dir)
rows = [r for r in pq.read_table(registrations).to_pylist() if r["region_stage"] == "region_assigned"]
dev = {r["photo_region_id"] for r in rows if r["pair_id"] in labels or r["photo_file_location_id"] in photo_labels}
others = sorted({r["photo_region_id"] for r in rows} - dev, key=lambda v: hashlib.sha256(f"mx3-calibration-sample-v1\0{v}".encode()).hexdigest())
chosen = [{"photo_region_id": v, "purpose": "dev_labelled"} for v in sorted(dev)] + [
    {"photo_region_id": v, "purpose": "random_unlabelled_sample"} for v in others[:sample]
]
pq.write_table(pa.Table.from_pylist(chosen), output)
print({"dev_regions": len(dev), "sample": min(sample, len(others)), "total_regions": len({r['photo_region_id'] for r in rows})})
