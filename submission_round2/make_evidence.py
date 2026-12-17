"""Build the evidence files for the NEXUS 2026 Round-2 submission (section MINH_CHUNG).

Outputs (in submission_round2/out/):
  Evidence_Links.pdf      links (GitHub) and a guide to the evidence files
  Code_and_Results.zip    the project reorganised as research evidence: one folder per kind of evidence,
                          results grouped by research question (RQ1-RQ4); no images, keys or duplicates
  (Paper_Draft.pdf is copied separately from paper/main_final.pdf.)

The zip is built from vocab-free-fgvr-audit/ (the clean copy pushed to GitHub), so build that first:
  .venv/Scripts/python.exe scripts/make_github_release.py
  .venv/Scripts/python.exe submission_round2/make_evidence.py
"""
import collections, os, re, zipfile
import fitz  # PyMuPDF

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "vocab-free-fgvr-audit") if os.path.isdir(os.path.join(ROOT, "vocab-free-fgvr-audit")) else ROOT
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
ZIP_NAME = "Code_and_Results.zip"
TOP = "vocab-free-fgvr-audit_evidence"

LINKS = {
    "Source code, protocols, results and logs (GitHub)": "https://github.com/DongDucNguyen/vocab-free-fgvr-audit",
}

# (pattern on the github_release path, destination prefix). The first match wins; the part of the path after the
# matched prefix is kept. None = leave the file out (it is elsewhere in the package or not evidence).
R1 = "04_results/RQ1_reproduction"
R2 = "04_results/RQ2_name_metrics"
R3 = "04_results/RQ3_realistic_discovery"
R4 = "04_results/RQ4_preregistered_fixes"
RULES = [
    # --- left out: duplicates of other files, competition documents, files for GitHub only ---
    (r"^submission_round2/", None),
    (r"^paper/.*\.pdf$", None),                         # the paper PDF is submitted as Paper_Draft.pdf
    (r"^\.gitignore$", None),
    (r"^docs/setup_and_commands_vi\.md$", None),        # superseded by README of 06_source_code
    # --- 01 paper ---
    (r"^paper/figures/", "01_paper/figures/"),
    (r"^paper/", "01_paper/latex_source/"),
    # --- 02 pre-registered protocols ---
    (r"^configs/(?=(pilot_c_metasel_v1|pilot_c_real_v1|pilot_c_v2|pilot_c_v3|pilot_c_v4|pilot_v4x|pilot_c_v5|pilot_c_v6)\.json$)",
     "02_preregistered_protocols/realistic_discovery_and_fixes/"),
    (r"^configs/(?=(plantnet_v1|vnmed_v1)\.json$)", "02_preregistered_protocols/plant_domain/"),
    (r"^configs/(?=improve_)", "02_preregistered_protocols/supervised_headroom/"),
    # --- 03 data (no images) ---
    (r"^outputs/manifests/", "03_data/image_lists/"),
    (r"^outputs/review/reviewed/", "03_data/synonym_lists/reviewed/"),
    (r"^outputs/pilot_b/synonyms/", "03_data/synonym_lists/automatic/"),
    (r"^datasets/vn_medicinal/", "03_data/plant_species_lists/viet_medi_species/"),
    (r"^datasets/plantnet300k/", "03_data/plant_species_lists/plantnet300k/"),
    (r"^outputs/vnmed/protocol/", "03_data/plant_species_lists/viet_medi_species/extraction/"),
    (r"^outputs/plantnet/protocol/", "03_data/plant_species_lists/plantnet300k/extraction/"),
    # --- 04 results by research question ---
    (r"^outputs/results/(?=(birds|pets)/pilot_c_)", R3 + "/fresh_lmm_runs/"),
    (r"^outputs/results/", R1 + "/classification_results/"),
    (r"^outputs/imported/", R1 + "/lmm_responses/"),
    (r"^outputs/vlm_runs/", R1 + "/lmm_responses_raw/"),
    (r"^outputs/vlm_pending/", R1 + "/lmm_requests/"),
    (r"^outputs/audit/", R1 + "/name_audit/"),
    (r"^experiments/local_vlm/", R1 + "/local_9b_lmm_test/"),
    (r"^outputs/pilot_b/", R2 + "/rescoring/"),
    (r"^outputs/review/", R2 + "/synonym_review/"),
    (r"^outputs/pilot_c_real/", R3 + "/longtail_settings/"),
    (r"^outputs/pilot_c/", R3 + "/offline_simulation/"),
    (r"^outputs/vnmed/", R3 + "/vietnamese_medicinal_plants/"),
    (r"^outputs/plantnet/", R3 + "/plantnet_control/"),
    (r"^outputs/plant_name_review_summary\.json$", R3 + "/plant_name_review_summary.json"),
    (r"^outputs/pilot_c_metasel/", R4 + "/v1_metadata_selection/"),
    (r"^outputs/pilot_c_v2/", R4 + "/v2_name_merging/"),
    (r"^outputs/pilot_c_v3_analysis/", R4 + "/v3_normalised_prototypes/analysis/"),
    (r"^outputs/pilot_c_v3/", R4 + "/v3_normalised_prototypes/"),
    (r"^outputs/pilot_c_v4/", R4 + "/v4_refinement_flowers_plantnet/"),
    (r"^outputs/pilot_v4x/", R4 + "/v4_confirmation_cars_dogs/"),
    (r"^outputs/pilot_c_v5/", R4 + "/v5_anchor07_aircraft_food/"),
    (r"^outputs/pilot_c_v6/", R4 + "/v6_transclip_vnmed2_dtd/"),
    (r"^outputs/study/", R4 + "/study_49_cells_8_methods/"),
    (r"^outputs/improvement/", "04_results/supervised_headroom/"),
    (r"^docs/5_ai_checks/", "04_results/ai_assisted_checks/"),
    # --- 05 research log ---
    (r"^docs/lab_notebook_vi\.md$", "05_research_log/research_log_vi.md"),
    (r"^docs/project_summary_vi\.md$", "05_research_log/project_summary_vi.md"),
    (r"^docs/proposal_vi\.md$", "05_research_log/proposal_round1_vi.md"),
    (r"^docs/paper_outline_vi\.md$", "05_research_log/paper_outline_vi.md"),
    (r"^docs/1_reproduction/", "05_research_log/notes_RQ1_reproduction/"),
    (r"^docs/2_name_metrics/", "05_research_log/notes_RQ2_name_metrics/"),
    (r"^docs/3_realistic_discovery/", "05_research_log/notes_RQ3_RQ4_realistic_discovery/"),
    (r"^docs/4_plants/", "05_research_log/notes_plant_domain/"),
    (r"^outputs/logs/", "05_research_log/run_logs/"),
    # --- 06 source code ---
    (r"^README\.md$", "06_source_code/README.md"),
    (r"^(?=(pilot_a|pilot_b|pilot_c|scripts|tests)/)", "06_source_code/"),
    (r"^(?=(requirements-local\.txt|requirements-lock\.txt|pytest\.ini)$)", "06_source_code/"),
]
# Clearer names for folders inside the package (exact path segments). Result files keep their original keys.
RENAME_SEGMENTS = {
    "fresh": "run1", "fresh_repeat_r2": "run2", "fresh_repeat_r3": "run3", "repeat_r2": "run2", "repeat_r3": "run3",
    "fresh_meta_upstream": "run1_handwritten_metadata", "meta_upstream": "run1_handwritten_metadata",
    "published": "released_names", "published_holdout": "released_names_test_overlap_removed",
    "batched_voting_initial": "released_names_batched_voting",
    "b3_fresh": "balanced_fresh_names", "b3_published": "balanced_released_names", "balanced3": "balanced",
    "dogs_b3": "dogs_balanced", "dogs_lt": "dogs_longtail", "cars_lt": "cars_longtail",
    "cars_published": "cars_balanced_released", "dogs_published": "dogs_balanced_released",
    "pilot_c_longtail": "longtail", "pilot_c_longtail_missing20": "longtail_missing20",
    "pilot_c_metasel_longtail": "longtail_fix_v1_metadata_selection",
    "pilot_c_metasel_longtail_missing20": "longtail_missing20_fix_v1_metadata_selection",
    "cars_v1": "cars", "dogs_v1": "dogs", "flowers_v1": "flowers", "pets_v1": "pets",
    "plantnet2": "plantnet_set2", "vnmed": "viet_medi_species", "clip_gt": "clip_true_names",
    "dev": "development_cells", "merge": "llm_name_merging", "names": "lmm_names",
    "replay": "replay_findr", "replay_finer": "replay_finer", "replay_efiner": "replay_efiner",
    "week3": "sbert_sensitivity", "offline_discovery": "simulated_discovery",
    "birds_v1": "birds_published_discovery", "birds_v2": "birds_clean_discovery",
    "qwen35_9b_q4": "qwen3.5_9b_q4", "qwen35_9b_q8": "qwen3.5_9b_q8",
}
# Image lists: <dataset>/<setting>.json
IMAGE_LISTS = {
    "birds.json": "birds/balanced_clean_train.json",
    "birds_published_holdout.json": "birds/balanced_released_test_overlap_removed.json",
    "pets.json": "pets/balanced_released.json",
    "cars_published.json": "cars/balanced_released.json",
    "flowers_published.json": "flowers/balanced_released.json",
    "v4x_dogs_b3.json": "dogs/balanced_released.json",
    "pilot_c_birds_longtail.json": "birds/longtail.json",
    "pilot_c_birds_longtail_missing20.json": "birds/longtail_missing20.json",
    "pilot_c_pets_longtail.json": "pets/longtail.json",
    "pilot_c_pets_longtail_missing20.json": "pets/longtail_missing20.json",
    "pilot_c_v4_flowers_longtail.json": "flowers/longtail.json",
    "pilot_c_v4_flowers_longtail_missing20.json": "flowers/longtail_missing20.json",
    "v4x_cars_longtail.json": "cars/longtail.json",
    "v4x_cars_longtail_missing20.json": "cars/longtail_missing20.json",
    "v4x_dogs_longtail.json": "dogs/longtail.json",
    "v4x_dogs_longtail_missing20.json": "dogs/longtail_missing20.json",
    "vnmed_balanced3.json": "viet_medi_species/balanced.json",
    "vnmed_longtail.json": "viet_medi_species/longtail.json",
    "plantnet_balanced3.json": "plantnet_set1/balanced.json",
    "plantnet_longtail.json": "plantnet_set1/longtail.json",
    "pilot_c_v4_plantnet2_longtail.json": "plantnet_set2/longtail.json",
    "pilot_c_v4_plantnet2_longtail_missing20.json": "plantnet_set2/longtail_missing20.json",
    "pilot_c_v5_aircraft_longtail.json": "aircraft/longtail.json",
    "pilot_c_v6_vnmed2_longtail.json": "vnmed2/longtail.json",
    "pilot_c_v6_vnmed2_longtail_missing20.json": "vnmed2/longtail_missing20.json",
    "pilot_c_v6_dtd_longtail.json": "dtd/longtail.json",
    "pilot_c_v6_dtd_longtail_missing20.json": "dtd/longtail_missing20.json",
    "pilot_c_v5_aircraft_longtail_missing20.json": "aircraft/longtail_missing20.json",
    "pilot_c_v5_food_longtail.json": "food101/longtail.json",
    "pilot_c_v5_food_longtail_missing20.json": "food101/longtail_missing20.json",
}


def rename(target):
    if target.startswith("03_data/image_lists/"):
        name = target.rsplit("/", 1)[1]
        return "03_data/image_lists/" + IMAGE_LISTS.get(name, name)
    parts = target.split("/")
    return "/".join([RENAME_SEGMENTS.get(p, p) for p in parts[:-1]] + parts[-1:])


SECRET = re.compile(rb"sk-or-v1-[0-9a-f]{20,}|sk-or-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{20,}|Bearer\s+[A-Za-z0-9_-]{30,}")
PRIVATE = re.compile(rb"[A-Za-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail|icloud)\.com", re.I)

README = """# Evidence package: What Does Vocabulary-Free Fine-Grained Recognition Measure?

NEXUS 2026 - Student Research & Innovation Forum, Research Track (Table A), Round 2.
Team: Duc Nguyen Dong, Nhu Quynh Le, Van Chien Dang; supervisor: Dr. Thi Thuy Quynh Dao - Posts and Telecommunications Institute of Technology (PTIT), Hanoi.
Full repository: https://github.com/DongDucNguyen/vocab-free-fgvr-audit

| Folder | Content | Supports |
|---|---|---|
| `01_paper/` | LaTeX source and figures of the paper draft (PDF submitted separately as Paper_Draft.pdf) | all |
| `02_preregistered_protocols/` | Protocol files frozen before the confirmation data were opened; each stores the SHA-256 of the code it ran | RQ3, RQ4, headroom |
| `03_data/` | Lists of every discovery and test image used (`image_lists/`), synonym lists for Flowers-102 and Cars, species lists of the plant subsets. No images | all |
| `04_results/RQ1_reproduction/` | Classification results of the re-runs, raw LMM requests and responses, name audit, local 9B LMM test | RQ1 |
| `04_results/RQ2_name_metrics/` | Re-scoring of CLIP, FineR, E-FineR and FiNDR with multi-name and hierarchical metrics; synonym review | RQ2 |
| `04_results/RQ3_realistic_discovery/` | Long-tail and missing-class settings, Vietnamese medicinal plants, Pl@ntNet control | RQ3 |
| `04_results/RQ4_preregistered_fixes/` | Fixes v1 to v6, their confirmations (v4: Cars, Dogs; v5: Aircraft, Food-101; v6: Viet Medi 2, DTD) and the 49-cell, 8-method study | RQ4 |
| `04_results/supervised_headroom/` | Classifier settings chosen on labelled validation data (outside the vocabulary-free protocol) | discussion |
| `04_results/ai_assisted_checks/` | AI-assisted checks of names and images (no domain experts were available) | RQ2, RQ3 |
| `05_research_log/` | Dated research log (`research_log_vi.md`), project summary, notes per research question, run logs with API call counts | process |
| `06_source_code/` | Code to reproduce every number (see its README) | all |

Naming: `03_data/image_lists/<dataset>/<setting>.json`, where *balanced* = 3 images per class (the benchmark
protocol), *longtail* = round(H/sqrt(rank)) images per class, *longtail_missing20* = the last 20% of classes unseen;
*released* = the discovery images and LMM names published by the FiNDR authors, *clean_train* = our train-only set;
*run1-run3* = complete re-runs of the LMM naming step. Folder names were made explicit for this package; keys inside
the result files keep the short names used by the code (e.g. `b3` = balanced, `v4x` = v4 confirmation on Cars/Dogs).

Notes in `05_research_log/` are written in Vietnamese; links inside them refer to the layout of the GitHub repository.
Images, datasets and model weights are public and are not included; `06_source_code/scripts/download_assets.py`
downloads them and checks their MD5. No API key is stored in any file.
"""


def build_zip():
    zp = os.path.join(OUT, ZIP_NAME)
    for old in ("code_results.zip",):
        if os.path.exists(os.path.join(OUT, old)):
            os.remove(os.path.join(OUT, old))
    count, unmatched, skipped = collections.Counter(), [], []
    seen = set()
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr(f"{TOP}/README.md", README)
        for dp, dns, fns in os.walk(SRC):
            dns[:] = [d for d in dns if d not in {".git", "__pycache__", ".tools", ".figlib"}]
            for fn in sorted(fns):
                rel = os.path.relpath(os.path.join(dp, fn), SRC).replace("\\", "/")
                for pat, dest in RULES:
                    m = re.match(pat, rel)
                    if m:
                        break
                else:
                    unmatched.append(rel); continue
                if dest is None:
                    continue
                target = rename(dest + rel[m.end():] if dest.endswith("/") else dest)
                data = open(os.path.join(SRC, rel), "rb").read()
                if SECRET.search(data) or PRIVATE.search(data):
                    skipped.append(rel); continue
                assert target not in seen, target
                seen.add(target)
                z.writestr(f"{TOP}/{target}", data)
                count[target.split("/")[0]] += 1
    return zp, count, unmatched, skipped


def build_links_pdf(zp, count):
    rows = "".join(f'<tr><td><b>{k}</b></td><td><a href="{v}">{v}</a></td></tr>' for k, v in LINKS.items())
    n = sum(count.values())
    html = f"""
<h2>Evidence and product links</h2>
<p><b>Project:</b> What Does Vocabulary-Free Fine-Grained Recognition Measure? An Audit of Reproducibility,
Name Metrics and Realistic Discovery<br/>
<b>Team:</b> Duc Nguyen Dong, Nhu Quynh Le, Van Chien Dang<br/>
<b>Supervisor:</b> Dr. Thi Thuy Quynh Dao<br/>
<b>Competition:</b> NEXUS 2026 - Student Research &amp; Innovation Forum, Posts and Telecommunications Institute of Technology (PTIT), Hanoi; Research Track (Table A)<br/>
<b>Round:</b> 2 (Semi-final), December 2026</p>
<h3>1. Links</h3>
<p>All links are viewable by anyone with the link and will stay unchanged until the end of 20/12/2026.</p>
<table border="1" cellpadding="4">{rows}</table>
<p>Images, datasets and model weights are not uploaded: they are public and are downloaded and checked (MD5) by the
code; CLIP features and classifiers are re-created by the code.</p>
<h3>2. Files submitted in this section</h3>
<table border="1" cellpadding="4">
<tr><td><b>Evidence_Links.pdf</b></td><td>This file.</td></tr>
<tr><td><b>Paper_Draft.pdf</b></td><td>Full paper draft in the ICCV 2027 format (6 pages + references; body updated for v6).</td></tr>
<tr><td><b>{ZIP_NAME}</b></td><td>{n} files, {os.path.getsize(zp)/1e6:.1f} MB, organised as research evidence (see table below).
Images and API keys are not included.</td></tr>
</table>
<h3>3. Content of {ZIP_NAME}</h3>
<table border="1" cellpadding="3">
<tr><td><b>01_paper</b></td><td>LaTeX source and figures of the paper draft</td></tr>
<tr><td><b>02_preregistered_protocols</b></td><td>protocols frozen (with SHA-256 of the code) before confirmation data were opened</td></tr>
<tr><td><b>03_data</b></td><td>lists of every discovery and test image; synonym lists; plant species lists</td></tr>
<tr><td><b>04_results</b></td><td>one folder per research question (RQ1-RQ4), plus supervised headroom and AI-assisted checks</td></tr>
<tr><td><b>05_research_log</b></td><td>dated research log, notes per research question, run logs with API call counts
(more than 3,500 LMM calls, about US$2.5)</td></tr>
<tr><td><b>06_source_code</b></td><td>code to reproduce every number</td></tr>
</table>
"""
    story = fitz.Story(html=html, user_css="body{font-family:serif;font-size:11pt;} td{font-size:10pt;}")
    out = os.path.join(OUT, "Evidence_Links.pdf")
    w = fitz.DocumentWriter(out)
    rect = fitz.paper_rect("a4")
    where = rect + (56, 56, -56, -56)
    more = True
    while more:
        dev = w.begin_page(rect)
        more, _ = story.place(where)
        story.draw(dev)
        w.end_page()
    w.close()
    # Story does not keep <a href>: add clickable areas over each printed URL
    doc = fitz.open(out)
    for page in doc:
        for url in LINKS.values():
            for r in page.search_for(url) or page.search_for(url[:40]) + page.search_for(url[40:]):
                page.insert_link({"kind": fitz.LINK_URI, "from": r, "uri": url})
    doc.saveIncr()
    return out


if __name__ == "__main__":
    zp, count, unmatched, skipped = build_zip()
    print("zip:", zp, f"{os.path.getsize(zp)/1e6:.1f} MB", dict(sorted(count.items())))
    print("unmatched (left out):", unmatched)
    print("secret/private (left out):", skipped)
    print("pdf:", build_links_pdf(zp, count))
