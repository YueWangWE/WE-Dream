# EgoWE website previews

The nine active EgoWE gallery clips are derived from EgoWE recordings supplied by the project collaborator on 2026-11-02. They replace the previous EgoVerse illustrations. No public dataset license is inferred or asserted.

## Delivery

Each clip is a contiguous 10- or 18-second excerpt at its original playback speed. The selected B framing removes lens borders and fills a 16:9 frame. For eight clips, a source-pixel safe crop was first downscaled to 960 × 720, then exported as the selected 960 × 540 comparison-page crop. The plastic-sorting clip is cropped directly from its original recording to retain the bottom of the source view, as described below. Final copies use H.264/yuv420p at 24 fps, CRF 21 medium, one-second keyframes, no audio, and faststart. Posters are taken at output time 0.25 seconds. No lens correction, stabilization, or speed change is applied. Every file passes full decoding, preserved duration/frame-count, and faststart checks.

Original recordings are retained separately from the website checkout. Source IDs, excerpt boundaries, original and delivery hashes, dimensions, durations and byte sizes are recorded in `data/dataset-media.json`. Expiring signed download credentials are not included in the website. The gallery's direct-video fallback uses its local web copy.

| Source recording | Excerpt (seconds) | Observed activity |
| --- | ---: | --- |
| `20260705_060006_UGXVVH/chunk_008` | 226–236 | Trim plastic housings |
| `20260715_011833_ZWYKUS/chunk_013` | 60–78 | Package plastic items |
| `20260718_023054_WKZZBU/chunk_006` | 100–118 | Assemble leafy stems |
| `20260719_112142_DHBYKJ/chunk_012` | 54–72 | Fasten a plastic housing |
| `20260723_004350_SEUPEV/chunk_013` | 65–83 | Shape cut pieces |
| `20260815_011558_BKWMNJ/chunk_005` | 140–158 | Assemble device housings |
| `20260823_061330_ZFRKUG/chunk_002` | 235–253 | Sort plastic components |
| `20260910_072438_HMAEHB/chunk_005` | 258–276 | Precision work at a microscope |
| `20260913_063838_KUFHVS/chunk_004` | 10–28 | Assemble cable connectors |

The activity labels describe visible manipulation; they are not official dataset task annotations. The plastic-sorting recording has limited hand visibility near the lower edge of the original view.

## Selected B framing

Active files end in `-b16x9-20261108`, except the corrected plastic-sorting clip, which ends in `-b16x9-hands20261108`. The original full-view, safe 4:3, and previous B copies remain retained.

| Clip | Crop within the 960 × 720 safe preview |
| --- | --- |
| `egowe-ugxvvh-008-s226` | 960 × 540 at (0, 72) |
| `egowe-zwykus-013-s60` | 960 × 540 at (0, 108) |
| `egowe-wkzzbu-006-s100` | 960 × 540 at (0, 180) |
| `egowe-dhbykj-012-s54` | 960 × 540 at (0, 180) |
| `egowe-seupev-013-s65` | 960 × 540 at (0, 180) |
| `egowe-bkwmnj-005-s140` | 960 × 540 at (0, 36) |
| `egowe-zfrkug-002-s235` | Direct source crop: 1056 × 594 at (680, 1154), scaled to 960 × 540 |
| `egowe-hmaehb-005-s258` | 960 × 540 at (0, 126) |
| `egowe-kufhvs-004-s10` | 960 × 540 at (0, 90) |

The plastic-sorting correction retains the same 235–253 second interval and reaches the original image's bottom edge at y = 1748. Its previous B crop ended at y = 1680, unnecessarily removing 68 pixels where the hands enter. This correction restores that visible content; it cannot restore hands that were outside the original camera view. The narrower framing of the other clips can exclude peripheral wrists or tools during large reaches.

## Retained historical assets

The old `egowe-human-wash-cloth.mp4` and matching poster are retained for historical versions and are not referenced by the current EgoWE gallery. Their original provenance is preserved below.

### Former EgoVerse illustration

This local video remains an explicitly labeled EgoVerse placeholder for the EgoWE mosaic. It is not presented as an EgoWE recording or an actual WE-Dream training example.

- Publisher: [official EgoVerse dataset browser](https://egoverse-research-workbench.vercel.app/).
- Original episode: `2026-04-10-09-30-40-261274`, task `wash_brown_cloth`.
- [Original publisher video](https://egoverse-research-workbench.vercel.app/api/media?id=2026-04-10-09-30-40-261274).
- Original source SHA-256: `de9c529b0c712c65b304bf108847fe6c70f7455071ed28923fb3c0a737cd638f`.
- No reuse license is stated by the source browser; no license is inferred here.
- Delivery transformation on 2026-10-24: removed the first 39 frames (1.3 s) of raised-arm waiting, retaining the other 363 source frames through the original ending. H.264/yuv420p, slow CRF 28, 640 × 360, 30 FPS, faststart; no spatial crop, speed change or end trim. The poster is output time 0.3 s.
- The cached original remains unmodified. Delivery/source hashes, duration, trim and motion-audit metadata are recorded separately in `data/dataset-media.json`.
- First-half-second contact sheets and exact-frame-count verification are retained in `docs/website-research/curation-20261024/dataset-audit/` in the development repository.
