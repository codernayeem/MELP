"""Identity groups with South Asian speech, from language labels only (no identity lookup of any kind).

    python -m fvmatch.download.idsets [--out resources/idsets]

  voxblink2_south_asian.txt  VoxBlink2 training speakers (resources/voxblink2_rows.parquet) whose language folder
                             (official asr_res majority label) is one of SA_VB2, with both a face and a voice row
  vox2dev_south_asian.txt    VoxCeleb2 dev speakers with at least 3 non-English clips (VoxLingua107 top-1 language,
                             'en' and 'cy' count as English) labelled with a South Asian language (SA_LID), and these
                             are at least half of their non-English clips

Both files are used as sampling groups (configs/system.yaml, train.id_groups). Bengali speech never enters the
training data (it is dropped at extraction), so it plays no part here.
"""

from __future__ import annotations

import argparse

import pandas as pd

from fvmatch import data as D
from fvmatch import paths

SA_VB2 = "hi ur ta te ml mr gu pa ne si kn sd".split()
SA_LID = {"hi", "ur", "ta", "te", "ml", "mr", "gu", "pa", "ne", "si", "kn", "sd"}


def voxblink2_ids() -> list[str]:
    r = pd.read_parquet(paths.RESOURCES / "voxblink2_rows.parquet")
    lang = r.uid.str.split(":", n=1).str[1].str.split("/").str[0]
    s = r[lang.isin(SA_VB2)]
    return sorted(set(s.identity[s.modality == "face"]) & set(s.identity[s.modality == "voice"]))


def vox2dev_ids(min_clips: int = 3, min_frac: float = 0.5) -> list[str]:
    v = pd.concat([pd.read_parquet(paths.features(s) / "items_voice.parquet", columns=["identity", "lid"])
                   for s in D.VOX2DEV])
    lab = v.lid.fillna("").str.split(":").str[0].str.strip()
    ne = v[~lab.isin(D.ENGLISH_LID)].assign(sa=lab[~lab.isin(D.ENGLISH_LID)].isin(SA_LID))
    g = ne.groupby("identity").sa.agg(["sum", "size"])
    return sorted(g.index[(g["sum"] >= min_clips) & (g["sum"] >= min_frac * g["size"])])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(paths.RESOURCES / "idsets"))
    a = ap.parse_args()
    for name, ids in (("voxblink2_south_asian.txt", voxblink2_ids()), ("vox2dev_south_asian.txt", vox2dev_ids())):
        p = paths.Path(a.out) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(ids))
        print(f"{p}: {len(ids)} identities")


if __name__ == "__main__":
    main()
