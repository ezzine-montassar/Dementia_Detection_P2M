## Plan: Sliding-Window Video Segment Preprocessor

Build a new robust preprocessing script that reads segment metadata from `segmants_visage.xlsx` (two sheets: `D` and `N`), maps videos by row order within each type, slices each segment, and writes 10-frame PNG clips with stride 3 and overlap 7 into `seperated_dataset/[Type]/[video_id]/[num_segment]/[num_clip]/`.

**Steps**
1. Phase 1 - Input schema validation and mapping design.
2. Define strict input contracts at runtime: required files (`segmants_visage.xlsx`, `downloaded_videos/`) and expected shape (two sheets named `D` and `N`; first column is video id; remaining columns are candidate segments).
3. Parse `segmants_visage.xlsx` sheet-by-sheet in wide format where column 1 is video id and all remaining columns are candidate segments.
4. Normalize sheet names to type labels `D` and `N` and ignore empty/non-segment cells.
5. Build ordered per-type local video lists from `downloaded_videos/dementia` and `downloaded_videos/normotypical`.
6. Resolve each sheet row to a local video path using row-order-within-type semantics (first row in `D` -> first dementia video file in sorted class list, same for `N`).
7. Add deterministic sanity checks and clear warnings for mapping drift: missing video, row overflow, empty segment cells, malformed segment strings. *depends on 2-6*
8. Phase 2 - Segment parsing and frame-window math.
9. Implement robust segment parser supporting `start-end` with either plain seconds (`12.5-18.2`) or timestamp forms (`00:01:02.5-00:01:07.9`).
10. Convert segment times to frame indices using source FPS from OpenCV, with boundary clamping to `[0, total_frames-1]`.
11. Apply sliding window using exact constants: window size 10, stride 3 (overlap 7).
12. Support tail policy selected by user: keep partial tail clips by padding to 10 frames with repeated last valid frame.
13. Skip and log segments/clips shorter than 10 frames when no valid seed frame is readable.
14. Phase 3 - Extraction and output writing.
15. Create output tree `seperated_dataset/[Type]/[video_id]/[num_segment]/[num_clip]/` deterministically.
16. Extract frames with OpenCV random access (`cap.set(CAP_PROP_POS_FRAMES, idx)`) and save as lossless `.png` files (`frame_0001.png` ... `frame_0010.png`).
17. Add retry-safe behavior per clip: if one frame is unreadable, attempt nearest valid fallback in segment before failing clip.
18. Log per-video and per-segment counters: clips created, clips skipped, frame read failures.
19. Phase 4 - UX, observability, and robustness.
20. Add CLI args for all paths, optional limits/debug mode, and verbosity.
21. Add tqdm bars at two levels: video-level progress and clip-level progress per segment.
22. Add exception handling around file I/O, Excel parsing, OpenCV open/read failures, and continue-on-error processing.
23. Emit final summary report and optional CSV log (`failed_items.csv`) for troubleshooting.
24. Phase 5 - Documentation deliverables.
25. Provide in-file docstring + Markdown section explaining setup, dependency install command, run command, and sliding-window math walkthrough for learners.
26. Include explicit examples of segment parsing and clip index generation.

**Relevant files**
- `d:/dementia_detection/segmants_visage.xlsx` - segment metadata source (first column id, remaining columns segments).
- `d:/dementia_detection/YTDemtalk.csv` - optional cross-check source for class ordering consistency (not required for primary mapping).
- `d:/dementia_detection/downloaded_videos/` - local raw videos used for extraction.
- `d:/dementia_detection/download_videos.py` - reference for class folder conventions and ordered naming.
- `d:/dementia_detection/timeTrack.py` - reference for frame/time handling patterns.
- `d:/dementia_detection/preprocess_segments_sliding_window.py` - new script to implement.

**Verification**
1. Run dependency install: `pip install pandas openpyxl opencv-python tqdm`.
2. Dry-run on first 2 videos per class with verbose logging to verify row-order mapping and resolved file paths.
3. Validate one known segment manually: confirm computed start/end frame indices from FPS match expected timestamps.
4. Confirm clip math: first three clip starts are `0, 3, 6` (relative to segment start), each clip folder contains exactly 10 PNG files.
5. Validate tail behavior: take the last 10 frames.
6. Confirm output path pattern exactly matches `seperated_dataset/[Type]/[video_id]/[num_segment]/[num_clip]/`.
7. Inject error cases (missing file, malformed segment, unreadable frame) and confirm warnings plus continued processing.
8. Review summary counters against folder counts to ensure accounting consistency.

**Decisions**
- Included: row-order mapping by type as specified by user (not ID filename matching).
- Included: type source from Excel sheet names (`D`, `N`), with `YTDemtalk.csv` only as optional consistency check.
- Included: input folder `downloaded_videos` (underscore).
- Included: tail clip padding to 10 frames (repeat-last-frame strategy).
- Excluded: model inference or face detection; this script is only segmentation-to-frame preprocessing.
- Included: Excel workbook is expected to contain exactly two working sheets (`D` and `N`) that define type partitioning.

**Further Considerations**
1. Video id usage in output path: recommended to use Excel first-column ID for `[video_id]` even though local file mapping is row-based, to preserve traceability.
2. If local videos are not already grouped under class folders, add an alternative resolver that indexes all `.mp4` files and maps by global order per type list.
3. If segment cells contain separators other than `-` (for example en dash), normalize before parsing to reduce data-cleaning failures.
