"""Stage 1: ChEMBL extraction, CHEMBL4296 (human SCN9A/Nav1.7) IC50. Fail loud.
Idempotent: a completed fetch whose file still matches its manifest SHA-256
is skipped (use --force to refetch)."""
import argparse, json, os, tempfile, time, requests
from common import ROOT, manifest, read_manifest, require, sha256, copy_local_to_dest, write_text_atomic
BASE="https://www.ebi.ac.uk/chembl/api/data"
def get(url,params=None):
    for attempt in range(6):
        try:
            r=requests.get(url,params=params,timeout=120,headers={"Accept":"application/json"})
        except requests.RequestException as e:
            print(f"retry {attempt} {url}: {e}",flush=True); time.sleep(5*(attempt+1)); continue
        if r.status_code==200:
            try: return r.json()
            except ValueError:
                print(f"retry {attempt} {url}: non-JSON body {r.text[:200]!r}",flush=True)
                time.sleep(5*(attempt+1)); continue
        print(f"retry {attempt} {url} -> {r.status_code}",flush=True); time.sleep(5*(attempt+1))
    require(False,f"GET {url} failed after retries")
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--force",action="store_true"); a=ap.parse_args()
    out=ROOT/"data/raw/chembl4296_ic50.jsonl"
    prev=read_manifest("01_fetch_chembl")
    if not a.force and prev and out.exists() and prev.get("sha256")==sha256(out) \
            and (prev.get("chembl_status") or {}).get("chembl_db_version")=="ChEMBL_37":
        print(f"SKIP 01_fetch_chembl: {out} matches manifest sha256 "
              f"({prev.get('records')} records, build={prev.get('package_build')}). --force to refetch.",flush=True)
        return
    status=get(f"{BASE}/status.json")
    require(status.get("chembl_db_version")=="ChEMBL_37",f"expected ChEMBL_37, got {status} — update protocol before proceeding, do not silently mix releases")
    target=get(f"{BASE}/target/CHEMBL4296.json")
    require(target.get("target_chembl_id")=="CHEMBL4296",str(target)[:500])
    require(target.get("organism")=="Homo sapiens",f"organism={target.get('organism')}")
    comps=target.get("target_components") or []
    accessions=[c.get("accession") for c in comps]
    require("Q15858" in accessions,f"UniProt Q15858 not in {accessions}")
    # Write locally, copy to Drive at the end: an interrupted fetch must not
    # leave a truncated .jsonl on Drive that later stages silently consume.
    n=0; offset=0; limit=1000; total=None; seen_ids=set()
    with tempfile.NamedTemporaryFile("w",suffix=".jsonl",delete=False) as fh:
        tmp=fh.name
        while True:
            page=get(f"{BASE}/activity.json",params={
                "target_chembl_id":"CHEMBL4296","standard_type":"IC50",
                "limit":limit,"offset":offset})
            acts=page.get("activities"); require(isinstance(acts,list),"no activities list")
            page_total=(page.get("page_meta") or {}).get("total_count")
            require(isinstance(page_total,int),f"no total_count in page_meta: {page.get('page_meta')}")
            if total is None: total=page_total
            require(page_total==total,f"total_count changed mid-fetch {total} -> {page_total} (database updating? rerun)")
            for act in acts:
                require(act.get("target_chembl_id")=="CHEMBL4296" and act.get("standard_type")=="IC50",str(act)[:300])
                aid=act.get("activity_id")
                require(aid is not None and aid not in seen_ids,
                        f"duplicate/missing activity_id {aid} — pagination unstable, rerun fetch")
                seen_ids.add(aid)
                fh.write(json.dumps(act)+"\n"); n+=1
            offset+=len(acts)
            print(f"{n}/{total}",flush=True)
            if offset>=total or not acts: break
    try:
        require(n==total,f"fetched {n} != total_count {total}")
        copy_local_to_dest(tmp,out)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    write_text_atomic(ROOT/"data/raw/chembl_status.json",json.dumps(status,indent=2))
    write_text_atomic(ROOT/"data/raw/chembl_target.json",json.dumps(target,indent=2))
    manifest("01_fetch_chembl",{"chembl_status":status,"target_pref_name":target.get("pref_name"),
        "accessions":accessions,"records":n,"file":str(out),"sha256":sha256(out),
        "query":"target_chembl_id=CHEMBL4296&standard_type=IC50"})
if __name__=="__main__": main()
