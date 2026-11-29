from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_io as IO

API = "https://api.platform.opentargets.org/api/v4/graphql"

MENDELIAN_CM = [
    "MYH7", "MYBPC3", "TNNT2", "TNNC1", "TNNI3", "TPM1", "MYL2", "MYL3",
    "ACTC1", "ACTA1", "MYH6", "TTN", "ACTN2", "BAG3", "LMNA", "FLNC", "DES",
    "DSP", "PKP2", "DSG2", "DSC2", "JUP", "TMEM43", "RBM20", "SCN5A", "VCL",
    "LDB3", "JPH2", "CSRP3", "NEXN", "TCAP", "PLN", "TTR", "GLA", "PRKAG2",
    "LAMP2", "RAF1", "PTPN11", "SOS1", "KRAS", "NRAS", "BRAF", "MAP2K1",
    "MAP2K2", "HRAS", "SHOC2", "CBL", "MYOZ2", "MYPN", "ANKRD1", "TRIM63",
    "MT-TL1", "CACNA1C", "ALPK3", "DMD", "EMD", "SYNE1", "SYNE2", "FHL1",
]

QUERY = """
query Target($id: String!) {
  target(ensemblId: $id) {
    id
    approvedSymbol
    approvedName
    biotype
    functionDescriptions
    proteinIds { id }
    tractability { label modality value }
    drugAndClinicalCandidates {
      count
      rows {
        id
        maxClinicalStage
        drug { id name maximumClinicalStage drugType }
      }
    }
    associatedDiseases(page: {index: 0, size: 15}) {
      count
      rows { disease { id name } score }
    }
  }
}
"""

APPROVED_STAGES = {"APPROVAL", "PHASE_4", "Approval", "approved"}

def gql(query: str, variables: dict, retries: int = 4) -> dict:
    payload = json.dumps({"query": query, "variables": variables}).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                API, data=payload,
                headers={"Content-Type": "application/json",
                         "User-Agent": "hf-multiomics/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode())
        except Exception as exc:
            if attempt == retries - 1:
                return {"error": str(exc)[:200]}
            time.sleep(2 ** attempt)
    return {}

def fetch_target(ensembl: str) -> dict:
    res = gql(QUERY, {"id": ensembl})
    t = (res.get("data") or {}).get("target")
    if not t:
        return {"ensembl_id": ensembl, "status": res.get("error", "not_found")}
    tract = {}
    for row in (t.get("tractability") or []):
        tract[f"{row['modality']}_{row['label']}"] = row.get("value")
    cand = t.get("drugAndClinicalCandidates") or {}
    drugs = cand.get("rows") or []
    approved = [d for d in drugs
                if d.get("maxClinicalStage") in APPROVED_STAGES
                or (d.get("drug") or {}).get("maximumClinicalStage")
                in APPROVED_STAGES]
    dis = (t.get("associatedDiseases") or {}).get("rows") or []
    hf = [d for d in dis if "heart failure" in d["disease"]["name"].lower()]
    cm = [d for d in dis if any(k in d["disease"]["name"].lower()
                                for k in ("cardiomyopathy", "cardiac",
                                          "myocard"))]
    return {
        "ensembl_id": ensembl, "symbol": t.get("approvedSymbol"),
        "name": t.get("approvedName"), "biotype": t.get("biotype"),
        "uniprot": (t.get("proteinIds") or [{}])[0].get("id", ""),
        "n_known_drugs": cand.get("count", 0),
        "n_approved_drugs": len(approved),
        "approved_drugs": ";".join(sorted({
            d["drug"]["name"] for d in approved
            if (d.get("drug") or {}).get("name")}))[:400],
        "max_clinical_stage": max(
            [str(d.get("maxClinicalStage", "")) for d in drugs] + [""]),
        "top_disease": dis[0]["disease"]["name"] if dis else "",
        "top_disease_score": dis[0]["score"] if dis else None,
        "hf_assoc_score": hf[0]["score"] if hf else 0.0,
        "cardio_assoc_score": cm[0]["score"] if cm else 0.0,
        "tract_sm_approved": tract.get("SM_Approved Drug"),
        "tract_sm_clinical": tract.get("SM_Advanced Clinical"),
        "tract_sm_high_qual_pocket": tract.get("SM_High-Quality Ligand"),
        "tract_sm_pocket": tract.get("SM_Has Pocket"),
        "tract_ab_approved": tract.get("AB_Approved Drug"),
        "tract_ab_clinical": tract.get("AB_Advanced Clinical"),
        "tract_ab_loc": tract.get("AB_High-Quality Ligand"),
        "tract_protac": tract.get("PR_Approved Drug"),
        "status": "ok",
    }

def main() -> int:
    import hf_genes as GN
    gt = GN.load()
    sym2ens = dict(zip(gt["symbol"], gt["gene_id"]))
    genes = set()
    missing = []
    for s in MENDELIAN_CM:
        e = sym2ens.get(s)
        if e:
            genes.add(e)
        else:
            missing.append(s)
    if missing:
        print(f"Mendelian symbols without an Ensembl id: {missing}")
    for path in (C.out("locus_layer_attribution_META_HERMES_FinnGen.tsv"),
                 C.work("mediation", "layer_attribution_per_gene_META_HERMES_FinnGen.tsv")):
        if os.path.exists(path):
            d = pd.read_csv(path, sep="\t")
            genes |= set(d["gene"].dropna().astype(str))
    if os.path.exists(C.work("qtl", "coloc_pqtl_manifest_META_HERMES_FinnGen.tsv")):
        d = pd.read_csv(C.work("qtl", "coloc_pqtl_manifest_META_HERMES_FinnGen.tsv"), sep="\t")
        genes |= set(d["feature"].dropna().astype(str))
    genes = {g for g in genes if g.startswith("ENSG")}
    print(f"querying Open Targets for {len(genes)} targets")

    cache = C.work("targets", "opentargets_cache.tsv")
    done = set()
    rows = []
    if os.path.exists(cache):
        prev = pd.read_csv(cache, sep="\t")
        rows = prev.to_dict("records")
        done = set(prev["ensembl_id"].astype(str))
    pending = sorted(genes - done)
    for i, g in enumerate(pending):
        rows.append(fetch_target(g))
        if (i + 1) % 25 == 0:
            IO.write_table(pd.DataFrame(rows), cache)
            print(f"  {i + 1}/{len(pending)} cached")
        time.sleep(0.15)
    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("No Open Targets target identifiers were available to query")
    IO.write_table(out, cache)
    status = out["status"].astype(str) if "status" in out else pd.Series(
        "", index=out.index
    )
    ok = out[status == "ok"]
    print(f"resolved {len(ok)}/{len(out)} targets")
    if ok.empty:
        raise RuntimeError(
            "Open Targets returned no successfully resolved targets. "
            "Check network access or the saved API errors in the cache."
        )
    mend = out[out["symbol"].isin(MENDELIAN_CM)] if "symbol" in out else out
    IO.write_table(mend, C.work("targets", "mendelian_cm_targets.tsv"))
    print("Mendelian CM genes resolved:", len(mend))
    return 0

if __name__ == "__main__":
    with IO.step_log("step12a_opentargets"):
        raise SystemExit(main())
