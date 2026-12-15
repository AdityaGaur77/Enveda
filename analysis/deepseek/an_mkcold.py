"""Build cold library parquets for the AN-COLD test.

--drop  comma-separated ingest_lib values to remove (default: enveda-180)
Only the columns load_library() reads are kept, so the file stays small enough for the local box.

Run: py -3.14 -X utf8 analysis/deepseek/an_mkcold.py --drop enveda-180 --out train_no_enveda.parquet
"""
import argparse
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work/an_cold"
COLS = ["ingest_lib", "inchikey14", "normalized_smiles", "adduct", "precursor_mz",
        "ms2_mzs", "ms2_normalized_intensities"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", default="enveda-180")
    ap.add_argument("--out", default="train_no_enveda.parquet")
    ap.add_argument("--batch", type=int, default=131072)
    a = ap.parse_args()
    drop = [x for x in a.drop.split(",") if x]
    out = WORK / a.out
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    src = pq.ParquetFile(ROOT / "data/train.parquet")
    writer = None
    kept = seen = 0
    for batch in src.iter_batches(batch_size=a.batch, columns=COLS, use_threads=False):
        table = pa.Table.from_batches([batch])
        seen += table.num_rows
        table = table.filter(pc.invert(pc.is_in(table.column("ingest_lib"), value_set=pa.array(drop))))
        if table.num_rows:
            if writer is None:
                writer = pq.ParquetWriter(out, table.schema, compression="zstd")
            writer.write_table(table)
            kept += table.num_rows
        del table, batch
    if writer is not None:
        writer.close()
    print("drop", drop, "rows", seen, "->", kept, "wall", round(time.time() - t0, 1), "s", out)


if __name__ == "__main__":
    main()
