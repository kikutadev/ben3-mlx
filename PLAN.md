# BEN3 MLX port
Goal: optimize BEN3 itself for standalone native Apple Silicon inference, with MIT source code and upstream weights downloaded separately under their original terms. Pursue the best measured latency, throughput, peak memory and alpha quality of the original BEN3 architecture and weights. No additional segmentation, detection, tracking or generative model is part of the inference pipeline. Muse-generated video is evaluation input only.
Completion: strict weight mapping; FP32 numerical parity against pinned upstream on representative images, FP16 quality and latency/memory benchmark, CLI and Python API, documented limitations, tests and public release after review.
Steps: pin upstream and inspect architecture/license; implement encoder and decoder, preprocessing and inference; verify weights and compare real outputs; optimize; review and publish.

## Current state
- Pinned upstream 852e1a702beec9ab1d2fed2f09c9e36899f14c4e; official and converted FP32 tensors identical (371/371).
- Native encoder/decoder, image and bounded batch API, CLI, tests and initial FP32/FP16 parity implemented. Fixed FP16 pooling overflow. See README for measured results.
- The separately released FP16 checkpoint matched the FP32 cast exactly (371/371); automatic download, native-only inference, CLI and visual compositing passed in a clean environment.
- Next: test broader images (photos, hair, translucent objects, line art) and video frame consistency; MPS comparison, repeated benchmark, release review. Source and initial weights are public with explicit early-development limitations; these gates remain for broader validation.

## Performance and quality frontier
- Establish repeated same-environment baseline, with peak allocator memory, single-image latency and batch throughput (not CPU-only speedup).
- Evaluate exact architectural optimizations: evaluate only chosen hypothesis; move linear projection before resize; fuse inference batch norm; avoid large interpolation intermediates. Retain only changes validated for numerical and visual parity.
- Compare FP32, FP16 and lower resolution/quantization separately; do not trade away boundary quality by default. Compare to MPS where supported.

## Hugging Face distribution
- Export FP32 and FP16 native MLX weights with explicit layout metadata, validate strict round-trip and real inference; model card and upstream licenses alongside weights. Host source on GitHub and weights on Hugging Face, no weights in GitHub.
- Native export validated: 355 inference tensors; both native files reproduced baseline alpha bit-for-bit on the local illustration.
- Source and weights published: https://github.com/kikutadev/ben3-mlx and https://huggingface.co/kikuta/BEN3-MLX. Native default checkpoint revision 06c94174e49bfec41a15298fcfc3ff79d2d185d1. Anonymous download, SHA-256 equality and inference verified for both precisions.
- Selected-hypothesis optimization retained (bit-identical in tested FP16/FP32 and batch 2); experimental Metal resize rejected for higher single-image peak memory and FP16 numerical drift.

## Frontier study
- Implemented optional 64-row halo-striped decoder residual blocks; FP16/FP32 15-image parity and eight labeled DIS5K examples recorded. Default path remains unchanged.
- Resolution sweep and 8/4-bit encoder quantization rejected as defaults because of quality loss; other algebraic/graph optimizations did not establish an overall win. Raw images and intermediate arrays are not kept.
- Next: controlled repeat measurements with idle GPU; broader stratified DIS5K and actual alpha-matting benchmarks, MPS comparison, video temporal consistency; investigate fused kernels and selective mixed-precision only if they improve measured tradeoffs. Do not call the eight-image subset a full benchmark.

## Next frontier: selective precision and graph optimization
- Profile encoder, decoder, and mask head separately on the real GPU; compare packed QKV, compiled pointwise blocks and selective encoder quantization against the same FP16 reference. Retain only a measured speed/memory benefit with no material alpha degradation; keep existing default otherwise.
- Use a broader, fixed labeled subset and actual photographs/illustrations; report worst-case boundary errors, not only global IoU.
- Completed selective 8-bit and packed QKV screening, encoder/decoder/head profiling, inference-only pruning, bounded FP32 pooling and 16 additional labeled DIS5K tests. Quantization/packed QKV not shipped. Optional horizontal flip ensemble improves average binary IoU on this subset at ~2x latency, not a proven alpha-matting improvement.
- Remaining: broader standardized alpha-matting evaluation, video streaming/temporal quality, and controlled profiler-driven kernel experiments. Do not claim hardware limits reached.

## Next frontier: fused rotary attention and alpha refinement
- Benchmark fused rotary embedding against the original with matched per-image timing and exact/near-exact alpha tests; only ship if a reliable win.
- Evaluate edge-aware full-resolution alpha refinement on actual soft-alpha ground truth (or explicitly labeled synthetic composites if unavailable); preserve default if quality is mixed.
- Implemented optional stripe-local guided alpha refinement and verified 29 AIM-500 viewer images, including a separate 14-image holdout. 26 labels are viewer JPEGs; canonical lossless evaluation remains open. Combined 4K inference passed. True transparent interior prediction remains a model limitation.
- Fused Metal RoPE retained as an experiment only (four bit-exact outputs, no reliable latency win). Next: controlled GPU timing and video temporal/streaming evaluation, lossless alpha benchmarks; investigate transparency-specific approaches without changing default BEN3 behavior.

## Streaming video frontier
- Add bounded iterator API and video CLI with sequential decode, inference and lossless alpha output; validate frame count, timing and decoded alpha, with no frame-list accumulation.
- Compare batch sizes on identical frames, track allocator peak and process RSS. Evaluate optional motion-compensated temporal blending against independent frames on known-motion composites and real video; do not ship smoothing if it causes significant ghosting or quality loss.
- Implemented bounded iterator inference, lossless MOV/MKV video output and opt-in motion-compensated alpha stabilization. Verified 60-frame output alpha byte parity, 16-frame batch/peak tradeoffs, and three known-motion AIM-500 sequences. Real illustrated video encoded and sampled frames visually reviewed. Default video batch=1, FP16. Audio and variable-frame-rate timestamps not implemented.
- Next: evaluate true moving/occluding video alpha ground truth and lossless canonical matting dataset; pursue faster attention/decode paths only with controlled matched accuracy/latency. Current ~3 fps at 1024px is not real-time 30 fps.

## Decoder algebraic fusion frontier
- Test collapsing the final pointwise projection and mask-head convolution, with exact padding/bias correction and independent classifier pooling. Compare synchronized baseline/optimized runs and soft-alpha parity on diverse images. Keep original path unless the quality/speed tradeoff is justified.
- Check rectangular encoder grids as a separate optional quality/speed tradeoff, not an equivalent replacement for square preprocessing.
- Rectangular inference with conservative 75% short-side floor implemented and tested on 16 development and 8 holdout images, plus paired video runs. Square remains default because rectangular inference reduces quality slightly. Two algebraic convolution fusions rejected for lack of reliable speed benefit.
- Remaining: controlled attention/decoder bandwidth optimization, approximate temporal reuse separately from exact inference, broader lossless matting benchmark. Real-time 30 fps not established.

## Bounded high-resolution mask head
- Evaluate halo-striped execution of the complete selected mask head (including transposed convolution), at unchanged model resolution. Compare peak memory, synchronized latency and soft alpha against unstriped inference; retain only useful schedules.
- Check rectangular grids, mixed mask choices, FP32 and FP16, and real image/video cases. Keep the standard path unless equivalent within the established numerical tolerances.
- Selected mask head striped with a three-row halo and 256-row tiles in low-memory mode. Six real images per FP16/FP32/rectangular mode plus 12-frame batch 1/2 streaming comparisons passed. Batch 2 peak reduced ~20.5%; no reliable speed win. Encoder chunking and forced attention rejected. Remaining: substantial latency gains require a different kernel/architecture or explicitly approximate temporal reuse; full lossless matting and natural video quality remain unverified.

## Temporal reuse and exact inference frontier
- Compare motion-compensated keyframe reuse to per-frame inference on moving natural/illustrated clips and known-alpha synthetic motion, measuring skipped forwards, full-resolution soft alpha error and worst failures. Keep approximation opt-in and reject unsafe defaults.
- Test fixed-grid encoder rotary caching and patch projection as exact optimizations. Release process-local GPU allocations between experiments; avoid interrupting unrelated work.
- Implemented optional gated keyframe alpha reuse (not encoder feature reuse), with direct keyframe warping, exact duplicate detection and local occlusion rejection. Final 40-frame evaluation across three clips: 13 approximate frames, zero reuse on the real pedestrian clip. All default paths unchanged. RoPE cache and patch GEMM rejected for lack of reliable performance benefit.
- Remaining: natural-video alpha ground truth and failure analysis on small/new foregrounds, controlled GPU profiling, and model-level architecture changes if significantly faster general-purpose inference is needed.

## Generated-motion quality frontier
- Generate a new challenging video through the existing Studio Muse workflow, rather than repeatedly measuring a near-static illustration. Preserve the source recipe and evaluate full-frame inference, optional edge refinement and keyframe reuse on the same decoded frames.
- Test conservative foreground color decontamination separately from alpha estimation on known-alpha composites. Do not change the default output without demonstrated quality benefits. Release local model allocations between experiments.
- Completed sampled evaluation of an existing Muse-generated dance clip (24 of 72 frames) and optional confidence-gated foreground RGB correction; 36 known-composite conditions plus five real generated-video frames and four-frame encoding integration. New Muse generation failed twice during Studio window detection; no new output was produced. Existing clip is retained at its original Studio location. Do not claim new generation or natural alpha accuracy.
- Next: restore Studio Muse generation through its own project workflow, then compare full native-rate clips with complex backgrounds, transparency and occlusion. Seek true foreground/alpha labels and controlled GPU profiling before claiming further general quality or speed gains.

- Recovered a newly generated 10-second Muse garden-dance video via direct worker and the actual preview Save dialog, without editing Studio. The earlier two Studio takes remain failed. Source and recipe are retained under research/generated-muse-20261203 (ignored by Git). Evaluated 24 spread frames plus 16 consecutive native-rate frames, five color-review frames and eight-frame FFV1 export. No reuse accepted; foliage occlusion and translucent garment interior remain quality limitations. Studio automation compatibility still needs separate repair.

## Multi-hypothesis quality and full-rate video frontier
- Measure all three native BEN3 hypotheses from the same encoder/decoder forward on labeled alpha examples; quantify classifier selection errors, oracle upper bound, averaging and confidence-gated alternatives. Avoid changing selection without held-out evidence.
- Evaluate consecutive generated Muse frames rather than sparse samples, compare temporal stabilization against known-motion alpha and inspect failure cases. Reuse retained generated source where useful; attempt a complementary new clip through the existing generation workflow. Keep model allocations bounded and release between runs.
- Implemented optional agreement-gated native three-head consensus and public raw hypothesis forward. 16 development + 16 holdout labels; production holdout partial-alpha MAE improved ~7%, latency +8%, peak +196 MB. Defaults unchanged; transparent-object holdout remains missing.
- Generated complementary Muse cat clip (240 frames, 24fps), recovered via preview menu after automatic save failure and released Muse before inference. Full 240-frame evaluation plus 48 contiguous garden frames completed. Both show lower motion-aligned edge difference with combined postprocessing; true video-alpha quality remains unverified. Occluding chair misclassification persists across all three heads and two resolutions. The occlusion failure is a documented BEN3 limitation, not a reason to add a separate segmentation model. Avoid claiming resolution/consensus can solve ambiguous foreground identity.

## Active scope and completion gates (user reconfirmed 2026-12-03)
- The external subject-mask integration was an unapproved scope expansion and has been removed from the current source tree. Its experiment remains in Git history only. Do not pursue multi-model foreground selection or tracking in this project.
- Prioritize model-level performance: compare identical 1024px inputs and weights on Apple GPU, synchronize every timed run, report warm and cold latency, throughput, MLX peak and process memory separately. Use repeated paired measurements against current MLX and PyTorch MPS; quantify variance and concurrent load. Profile attention, MLP, convolution and memory traffic, comparing measured work to hardware ceilings. Only retain a change if its benefit is demonstrated at equivalent output quality.
- Evaluate actual alpha quality against lossless labeled inputs, alongside upstream numerical parity. Include fine hair, transparent materials, natural images, illustrations and motion. Generated Muse clips are useful for qualitative/video tests, not ground-truth alpha or a reason to add models.
- Preserve the original BEN3 default behavior. Report lower resolution, approximate reuse and optional postprocessing separately from native model speedups. No new features solely to increase the count of experiments.
- Finish when further plausible native optimizations fail measured acceptance gates or their costs are quantified; report residual bottlenecks and the limitations of the evidence, rather than declaring a theoretical limit reached. Release only reviewed, reproducible improvements.

## Pointwise projection frontier (2026-12-04)
- Compare native 1x1 convolutions with explicit NHWC matrix multiplication on identical real inputs and weights, in alternating synchronized trials. Check FP16/FP32 alpha parity, peak allocator memory and latency; retain only if reproducibly beneficial. Use existing Muse footage for this exact-inference experiment; new image/video generation is reserved for qualitative cases not covered by existing inputs, using image/video generation respectively.
- Implemented the square-grid pointwise GEMM path; normal FP16/FP32 peak reduced 5.7% with thresholded IoU 1.0 across tested Muse frames and an upstream example sheet. Rectangular and low-memory paths retain convolution due to memory regression/no benefit. The small latency difference is not a general speedup claim. See benchmark JSON and README.
- Next: controlled encoder/decoder/head stage profiling and a matched MPS rerun, then canonical lossless alpha labels and challenging qualitative generated image/video cases. Do not infer a hardware ceiling or natural matting quality from the pointwise experiment.

## Attention alignment and decoder lifetime (2026-12-04)
- Measure synchronized stage costs on the current native FP16 path; compare exact token alignment in SDPA (mask padded keys) and deepest-first decoder projection scheduling. Use paired GPU runs and soft-alpha parity; only adopt reproducible gains. Record rejected variants and retain existing defaults otherwise.
- Completed two-frame stage profiling and matched current MPS comparisons (two warm-ups, four measured runs per input, no CPU fallback). FP16 MLX ~287 ms versus matched MPS ~609 ms, FP32 ~384 versus ~683 ms. Lower-load paired runs reject aligned SDPA, lazy/eager deepest-first scheduling and ordinary-path chunked classifier pooling. Six low-memory stripe schedules screened; head384 increases batch-2 peak by ~302 MB and does not improve FP32, so keep current defaults. Stage and matched GPU measurements published; no production changes from these experiments.
- Remaining: establish controlled FP16 batch-1 head tile performance if further evidence warrants; explore actual attention/MLP kernel efficiency with hardware counters, and obtain canonical lossless alpha labels. Do not stop or interfere with unrelated image generation. New qualitative assets through ego/Muse only; no new assets needed for these paired GPU measurements.

## Lossless alpha quality and encoder arithmetic frontier (2026-12-04)
- Evaluate the original-resolution AIM-500 default parquet (not the re-encoded viewer samples); pin source revision and report category/type slices. Compare unchanged alpha, edge refinement, and native consensus on a fixed stratified subset; use holdout before changing defaults.
- Screen alternative GELU arithmetic and residual/projection fusion with identical inputs; retain only demonstrated quality-preserving performance gains. Existing Muse clips suffice for arithmetic comparisons; generated images are not alpha ground truth.
- Completed original-resolution PNG alpha evaluation on 52 distinct AIM-500 mirror images (26 development + 26 holdout, each 8 transparent); pinned revision and verified parquet SHA-256. Holdout partial-alpha MAE improved 13.1% with existing consensus + luminance refinement. Transparent-only IoU remains ~0.38. RGB-guided refinement rejected because partial-alpha metrics worsen compared with luminance refinement. Both GELU approximations rejected for no speed/quality win.
- Remaining: full 500-image original-resolution evaluation with official metrics (including gradient/connectivity), further exact encoder kernel profiling including residual/projection fusion, and broader qualitative generated image/video cases. Current 52-image stratified metrics are not a full benchmark; no new runtime algorithm adopted in this round.

## Full AIM-500 and projection residual frontier (2026-12-04)
- Run original-resolution full-set evaluation with checkpointed per-image metrics, including official whole-image gradient/connectivity definitions. Reuse a single native three-head forward for classifier and consensus masks where parity holds. Report category/type slices and compare optional refinement, without tuning against the test set.
- Test residual/projection fusion separately on retained Muse inputs; preserve checkpoint layout and reject numerical or performance regression. New assets only using image/video generation when needed.
- Completed all 500 unique original-resolution AIM-500 images; production selected-only and all-head chosen alpha are bit-identical on every image. Full-set combined refinement/consensus reduces partial-alpha MAE 22.75%, gradient 43.05%, MAD 5.56%; 87 images worsen in MAD, including a mean furniture regression. Transparent 34-image IoU only 0.5061. Official metric definitions implemented and independently checked for connectivity. Results and reproduction script published; no dataset bytes retained.
- Screened attention/MLP/both residual-projection fusion in FP16/FP32; no reliable speed benefit and FP16 numerical changes, not adopted. No runtime algorithm change this round.
- Remaining: hardware-counter-backed kernel profiling and independent hard-case quality assessment. Use existing quantitative results to isolate model limitations; avoid tuning on AIM-500 test labels. New qualitative cases, if generated, must use image/video generation. No general hardware-limit or transparent-matting completion claim.

## Transparent-material resolution and Metal profiling frontier (2026-12-04)
- Diagnose transparent-category failures on all 34 original-resolution labels at fixed 768/1024/1536 model grids; report selected, oracle among native heads (diagnostic only), and refined output, including latency/peak and alpha interior errors. Do not tune on test labels or silently change default.
- Capture a real Metal System Trace if available and inspect exported GPU timing/counter tables. If counters are not exposed, report this explicitly; do not claim hardware saturation.
- Screen combined first convolution of all three native mask heads versus separate convolutions, with matched consensus output, peak memory and synchronized latency. Retain only a measured win.
- Completed all 34 transparent labels at 768/1024/1536. Oracle head selection and 1536 grid provide only small gains while 1536 costs ~2.8x 1024 time. No resolution change or label-tuned routing adopted.
- Captured Metal System Trace: active compute interval union 4.550 s over 5.053 s; no hardware counter rows with available standard CLI template. No occupancy or theoretical peak claim.
- Adopted packed first 3x3 convolution on normal square batch-1 all-head path: FP16 1024 ~4% faster, peak ~134 MB lower; FP32 ~3% faster, 1536 FP16 ~3% faster. Bit-identical native masks/consensus in tested real frames and all 34 transparent labels. Low-memory packing rejected for higher peak; rectangular and multi-image paths unchanged. 47 tests pass.
- Remaining: independent hard-case qualitative assets using generated images/video if required, hardware counter configuration or another supported profiler, and further exact kernel changes only if justified by measured gains. Do not claim the theoretical hardware limit or solve transparent interiors with a separate model.

## Selected-head scheduling and streaming output frontier
- Benchmark GPU-side selection of the existing head weights (avoid classifier-to-host synchronization), compare output parity, latency and peak against selected-only reference in FP16/FP32. Preserve low-memory and batch paths unless validated.
- Profile source-resolution alpha reconstruction and lossless video I/O, then compare bounded CPU/GPU overlap; retain only measured wins without changed alpha, frame order, or resource lifetime.
- GPU-side selected head weights tested FP16/FP32 and aspect/1536; exact masks but negligible latency gain, up to 1.21 GB higher peak. Rejected.
- Measured decode/preprocess/postprocess overhead (~6–7 ms before encoding versus ~288 ms forward at 720p). No overlap implementation tested/adopted; measured upside limited for those stages.
- Implemented fused source-resolution Metal alpha reconstruction on outputs >=4 million pixels, retaining small-output/CPU path. 8K uint8 reconstruction 11.8–13.3 to 2.4–3.1 ms, stage peak 828 to 258 MB, exact tested outputs. Full 8K mask API roughly 3–4% faster without refinement; inference peak unchanged. Tested FP16/FP32, normal/low-memory, refinement, rectangular and degenerate dimensions, CPU fallback, and four lossless 4K FFV1 frames. 65 tests pass.
- Remaining: hardware-counter-level evidence remains unavailable via standard trace template; independent hard-case qualitative assets, dedicated CPU refinement optimization on very large outputs, and further native kernels only where measured bottlenecks justify them. No theoretical saturation claim.

## Sparse source-resolution refinement
- Preserve the current luminance-guided filter and uncertainty gate. Screen bounded spatial tiling, exact skipped empty tiles and CPU allocation reductions on real retained Muse masks at 720p/4K/8K; evaluate float and uint8 equality, dense and sparse edge cases.
- Adopt only measured speed or memory gains with equivalent output; compare full API timings. Keep model architecture and weights unchanged.
- Implemented adaptive sparse refinement, preserving exact output in the tested real/synthetic cases. 8K stage 495–504 to 180–185 ms; fresh-process synthetic RSS ~603 to ~459 MB. Full 8K refined API 1067–1103 to 764–798 ms under variable load. Fixed tiling alone rejected for dense slowdown; dense stripes use full width. 70 tests pass.
- Remaining: independent challenging qualitative materials (generated images/video if needed), hardware-counter configuration or supported alternative, and additional native attention kernels only with convincing benefit. No theoretical saturation claim; transparent interior failures remain a documented checkpoint limitation.

## Attention dispatch frontier
- Use actual projected Q/K/V from the trained encoder to compare full multi-head SDPA with head-as-batch, head grouping, and contiguous value layouts; quantify kernel-only and full-model timings, peak memory, alpha parity, and shape sensitivity. Reject changes without reproducible gains.
- Query available Metal counter sets through public MTLDevice API to establish whether hardware counters can be accessed on this device; do not equate timestamps with occupancy.
- Screen exact sparse foreground RGB decontamination: only soft uint8 alpha may change, use the original one-radius neighborhood and dense fallback. Compare real 4K/8K source outputs and dense masks before adoption.
- Completed real Q/K/V dispatch screening at FP16 1024/1536 and FP32 1024; exact layouts/grouping do not improve the standard SDPA reliably; prefix split changes FP16 values. All rejected. Public Metal device query confirms timestamp-only counter capability on this host; no hardware saturation claim.
- Implemented sparse RGB correction with dense fallback. 8K stage 2.86–2.93 s to 0.83–1.25 s; full refined RGBA API 3.44–3.62 s to 1.53–1.57 s. Exact RGB/RGBA on tested real and synthetic cases; 76 tests pass.
- Remaining: independent difficult qualitative inputs and broader device compatibility; further native kernels only where a genuinely new measurable optimization remains. Current checkpoint's transparent interiors remain limited; no additional model or theoretical saturation claim.

## Sustained video inference and batch throughput
- Measure full-rate, bounded-memory streaming on retained Muse clips with batch sizes 1/2/4 and normal/low-memory modes. Record synchronized throughput, memory plateau, and per-frame alpha agreement against batch one; include encoding separately. Preserve quality and frame order.
- Diagnose practical batch scheduling and video failure handling; adopt a runtime improvement only if measurable, exact or within established parity tolerances. No new video model.
- Completed 24-frame batch 1/2/4 screen; batch 2 exact uint8 alpha hashes within each mode, batch 4 differs and no meaningful throughput gain. Keep batch 1 default.
- Sustained normal 120 frames at 3.393 fps and low-memory batch 2 all 240 frames at 3.365 fps; peak stable and allocator cache reported separately. Finite clips only, not hours-long endurance.
- Implemented bounded CPU output overlap only for >=4M pixels with RGB decontamination; 4K lossless 8-frame pairs 1.53–1.64x faster, exact RGBA hashes, unchanged MLX peak and ~62 MB higher process peak RSS. 78 tests pass. Other configurations unchanged.
- Remaining: independent challenging quality cases (generated images/video if needed), native 4K and longer high-quality video endurance, broader Apple Silicon devices, and only substantively new native-kernel improvements. No theoretical hardware limit claim.

## Public execution gallery
- Publish a static GitHub Pages gallery from main/docs without custom GitHub Actions. Use actual BEN3 RGBA results on generated imagery (generated stills and retained Muse frames), not simulated masks. Compare aligned original/cutout with a draggable vertical split, checkerboard background and keyboard/touch support. Include difficult failures, processing settings, provenance and a compact performance page.
- Verify image dimensions/alpha, accessible interaction and public HTTP delivery; only report live URL after verification. Keep published assets bounded; no third-party dataset redistribution without clear rights.
- Generated three new stills with GPT Image 2.6 and processed four retained Muse frames. Seven actual RGBA outputs, lossless WebP alpha verified against output, source dimensions preserved. Added a static two-page gallery and reproduction script. Pages configured on main/docs; public verification pending.
- Public Pages verified HTTP 200 on 2026-12-04: seven comparisons, 14 decoded images; actual pointer drag 50→82%, keyboard 82→81%, dark background, performance page navigation, 390px viewport one-column layout without overflow. Browser task closed. GitHub Pages uses main/docs branch publishing; no custom workflow. Gallery complete. Native 4K endurance and other Apple Silicon generations remain separate unverified limits.

## Anime-focused gallery expansion
- Add original GPT Image 2.6-generated anime character art, with detailed backgrounds and differing silhouettes, using the existing BEN3 processing settings. Prioritize anime in display order and preserve previous comparisons. Verify alpha and public slider behavior, record provenance.
- Added three new GPT Image 2.6-generated anime illustrations (lantern traveler, city afternoon, starlit mage), all 1672×941, from the reused generation conversation. All seven previous examples retained, including the winter illustration; ten total, anime first. Actual lossless alpha outputs verified, no hand edits. Incremental gallery rebuild preserves unrelated assets. Public delivery verified: all 20 images decoded, anime first, actual slider drag 50→76% and dark background switching succeeded. Browser task closed. Per-image timings varied under concurrent load; not a matched speed benchmark.

## README preview and Japanese Pages
- Capture the real public comparison sliders for a clickable README lead image. Add Japanese gallery and performance pages with explicit language navigation, shared assets and identical benchmark values; verify both languages on Pages.
- Completed: cropped actual public gallery capture of two comparison sliders for clickable README lead image; added Japanese gallery and performance pages, ten translated captions, localized controls and accessible labels. Numeric benchmark cells match. Verified Japanese and English pages on public Pages, drag to 72%, background selector and language navigation. Versioned shared assets to resolve stale cached labels.

## Public documentation review
- Keep README focused on installation, shipped features, representative measurements and licensing. Keep detailed experiment data and scripts; use Git history for superseded results and internal workflow notes. Simplify both gallery languages, use model names only when established, and remove unreliable per-image latency from the public UI. Verify published assets and numerical consistency.
