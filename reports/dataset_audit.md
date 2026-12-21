# ParkIt Phase 2 — Dataset Audit Report

## 1. Overview
- **Total Images Audited:** 973
- **Unique Images (SHA256):** 973 (0 exact byte-for-byte duplicates)
- **Corrupted / Unreadable Images:** 0
- **Unsupported Formats:** 0
- **Small Dimension Images (< 320px):** 2 (see `image_quality_report.csv`)
- **Potential Similar Image Pairs (dHash ≤ 4):** 368 pairs (see `duplicate_report.csv`)

## 2. Source Breakdown
| Source Category | Original Folder | Image Count |
|---|---|---|
| Real Images | `294 Real Images` | 294 |
| REC Parking Photos | `REC Parking Photos` | 617 |
| Synthetic Images | `Synthetic Parking Images` | 62 |

## 3. Format & Resolution Distribution
- **Formats:** `.jpg` (916), `.png` (55), `.jpeg` (2)
- **Top Resolutions:**
  - `4096x3072`: 606 images (predominantly `REC Parking Photos`)
  - `1280x960`: 147 images
  - `1280x1707`: 30 images
  - `1280x853`: 23 images
  - `1280x720`: 15 images

## 4. Deliverables Generated
- `reports/dataset_inventory.csv` — Full per-image metadata (ID, source, dimensions, aspect ratio, size, readability, SHA256).
- `reports/dataset_summary.json` — Machine-readable summary statistics.
- `reports/duplicate_report.csv` — 368 near-duplicate/similar image pairs flagged by perceptual dHash.
- `reports/image_quality_report.csv` — 2 images flagged for small dimensions.
- `contact_sheets/` — Visual contact sheets grouped by source folder with `PKT_XXXX` IDs.
- `documentation/dataset_review_template.csv` — Manual review template for vehicle diversity (`car`, `motorcycle`, `scooter`, `auto_rickshaw`, `bus`, `van`, `truck`, `other_uncertain`), occlusion, and lighting.

## 5. Decisions Requiring Manual Confirmation
1. **Near-Duplicate Pairs (368 pairs):** Review `duplicate_report.csv` and corresponding contact sheets to decide whether consecutive/burst parking photos should be kept or pruned before splitting `train`/`val`/`test` (to prevent data leakage).
2. **Small Dimension Images (2 files):** Inspect `image_quality_report.csv` to decide whether to exclude them.
3. **Source Relationship:** Confirm whether `294 Real Images` and `REC Parking Photos` can be merged into a single real-world pool or should remain stratified.
4. **Vehicle Diversity Assessment:** Use `documentation/dataset_review_template.csv` alongside `contact_sheets/` to record which of the 7 candidate vehicle classes are actually present.
