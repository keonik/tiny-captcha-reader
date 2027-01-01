# Reading in the browser: ONNX Runtime Web, tract and a Blood engine

**Over one simulated 20 Mbit/s line, Blood with 8-bit weights gives its first answer soonest: 530 ms
in Chromium against 700 ms for a reduced ONNX Runtime Web build that preloads its files (24% less
time), and 662 against 827 ms in WebKit (20% less).** With float32 weights the lead is small: 10% in
Chromium and 7% in WebKit. Stock ONNX Runtime Web, also preloading, takes 1,623 and 1,719 ms with
8-bit weights. With float32 weights, four threads change ONNX Runtime's first answer by under 10 ms
and need the `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers; WebGPU,
float32, takes 3,395 and 3,438 ms. Loaded as the plain API does it, one file after another, the
reduced build takes 838 and 968 ms, so part of the lead over it is how a page loads it.

It is slower per image. In Chromium it takes 11% longer than the reduced ONNX Runtime build on one
thread (12% longer than stock) and 18% longer than tract. ONNX Runtime on four threads is 3.9 times as
fast, given those two headers, and WebGPU is 6 times as fast.

The Blood engine is 11 kB (brotli) against 391 kB for the reduced build and 2,473 kB for stock, but
the weights are most of a download: 3,002 kB against 3,387 and 5,465 kB with float32, 742 kB against
1,130 and 3,206 kB with 8-bit weights. The reduced build is not something to `npm install`: it is
compiled from ONNX Runtime's source for this model, and again when the model changes operators.

Every contender reads the same 998 of 1,000 test captchas in Chromium and WebKit.

Timings are from an Apple M4 Max and Playwright's Chromium and WebKit. Each row says which run it is
from.

## Opening the demo

The public page reads with the Blood engine and 8-bit weights only: see
[demo/README.md](../demo/README.md). The comparison below runs from [bench/](../bench/README.md).

## What decides it

"Clean" means no sample saw a load above 6 and no heavy job was found beside the run. Load alone is
not enough: one run under about 6 read 10 to 14% slow. Chromium time per image has two clean runs that
agree; the other timings have one.

| | Blood | ORT reduced | ORT stock | best other | runs |
| --- | ---: | ---: | ---: | --- | --- |
| engine, brotli, kB | 11 | 391 | 2,473 | reduced ORT | not timed |
| engine and float32 weights, brotli, kB | 3,002 | 3,387 | 5,465 | reduced ORT | not timed |
| engine and 8-bit weights, brotli, kB | 742 | 1,130 | 3,206 | reduced ORT | not timed |
| first answer at 20 Mbit/s, 8-bit, Chromium, ORT preloading, cold, ms | 530 | 700 | 1,623 | reduced ORT | one, clean |
| first answer at 20 Mbit/s, 8-bit, WebKit, ORT preloading, cold, ms | 662 | 827 | 1,719 | reduced ORT | one, clean |
| first answer at 20 Mbit/s, float32, Chromium, ORT preloading, cold, ms | 1,462 | 1,620 | 2,518 | reduced ORT | one, clean |
| first answer at 20 Mbit/s, float32, WebKit, ORT preloading, cold, ms | 1,593 | 1,712 | 2,617 | reduced ORT | one, clean |
| first answer at 20 Mbit/s, 8-bit, Chromium, ORT one file after another, cold, ms | 530 | 838 | 1,770 | reduced ORT | one, clean |
| first answer at 20 Mbit/s, 8-bit, WebKit, ORT one file after another, cold, ms | 662 | 968 | 1,856 | reduced ORT | one, clean |
| first answer at 20 Mbit/s, float32, Chromium, ORT one file after another, cold, ms | 1,462 | 1,769 | 2,689 | reduced ORT | one, clean |
| first answer at 20 Mbit/s, float32, WebKit, ORT one file after another, cold, ms | 1,593 | 1,889 | 2,781 | reduced ORT | one, clean |
| per image, Chromium, one thread, ms | 11.4 | 10.2 | 10.1 | tract, 9.6 | two, clean |
| per image, Chromium, ORT on 4 threads / WebGPU, ms | 11.4 | 3.0 | 3.0 / 1.9 | WebGPU, 1.9 | two, clean |
| per image, WebKit, one thread, ms | 12 | 11 | 11 | tract, 10 | one, light jobs beside it |
| per image, WebKit, ORT on 4 threads / WebGPU, ms | 12 | 3 | 3 / 3 | | one, light jobs beside it |
| page process memory, 8-bit, Chromium, MB | 48 | 70 | 154 | reduced ORT | one, clean |
| page process memory, 8-bit, WebKit, MB | 55 | 101 | 181 | reduced ORT | one, clean |
| page process memory, float32, Chromium, MB | 63 | 83 | 157 | reduced ORT | one, clean |
| page process memory, float32, WebKit, MB | 67 | 107 | 187 | reduced ORT | one, clean |
| page process memory, ORT on 4 threads / WebGPU, Chromium, MB | | 95 | 173 / 322 | | one, clean |
| page process memory, ORT on 4 threads / WebGPU, WebKit, MB | | 119 | 204 / 750 | | one, clean |

The memory figures are the page process. Counting every browser process, the 8-bit lead over the
reduced build in Chromium is 21% (77 against 98 MB), not the page process's 31%.

With Chromium's 4x CPU throttle, a rough stand-in for a phone, an image on one thread takes 45.9 ms
in Blood, 42.1 ms in the reduced build, 42.0 ms in stock ONNX Runtime and 40.3 ms in tract (one clean
run). The throttle does not slow workers or the GPU, so threads and WebGPU are left out.

8-bit weights do not make inference faster in any engine here (Chromium). They do cut download, first
answer over a slow line and, for Blood and reduced ONNX Runtime, memory. The one static-quantisation
setup tried was 5% slower than float in stock ONNX Runtime (10.6 against 10.1 ms).

## Settings

| | ONNX Runtime Web, stock | ONNX Runtime Web, reduced | tract | Blood |
| --- | --- | --- | --- | --- |
| version | 1.31.1 from npm | 1.31.1 from source, emsdk 4.0.23 | 0.23.12, rustc 1.100.0 | Blood 0.0.25, clang 22 |
| build | as published | minimal build, MinSizeRel, only this model's operators and types, no exceptions or RTTI | opt-level 3 and z, LTO, then `wasm-opt` 134 | release, then `wasm-opt` 134 |
| SIMD | 128-bit | 128-bit | simd128 | simd128, no relaxed SIMD |
| threads | 1, 4; WebGPU | 1, 4 | 1 | 1 |
| model | ONNX | ORT format | ONNX | own format |

Same folded weights everywhere; 8-bit is one int8 scale per output channel, with the same values in
ONNX and Blood (`ort-1t-int8-compute` is the exception: static quantisation by ONNX Runtime). Batch 1.
Apple M4 Max, macOS 27.3; Playwright's Chromium 161.0.8219.4 and WebKit 27.2. Every page is
cross-origin isolated, so ONNX Runtime can use threads.

- **Sizes**: every file a browser fetches for the engine, JavaScript included, and the model,
  compressed offline. The page's own preprocessing is the same for all and left out.
- **First answer**: from navigation to the decoded text of one captcha, in a new profile (cold) and on
  the next load in it (warm). "Paced" is the harness's server holding every response to one shared
  20 Mbit/s line with 40 ms latency, sent as brotli compressed beforehand. Blood and tract fetch their
  files in parallel. ONNX Runtime is measured twice: as the plain API loads it, one file after
  another, and in the `-preload` rows, which fetch its script, WebAssembly and model together. The
  float32 rows above give ONNX Runtime the faster of one and four threads.
  WebKit asks for brotli only over HTTPS; the harness sends it anyway and WebKit decodes it.
- **Time per image**: inference only, 200 images after 20 to warm up, five rounds.
- **Memory**: resident memory sampled every 25 ms, less that of an empty page.

## Caveats on these numbers

| data | status | runs |
| --- | --- | --- |
| sizes, accuracy, layer checks | not timed | one |
| time per image, Chromium | clean | two that agree |
| time per image, WebKit | light jobs ran beside it | one, medians within 3% of a disturbed one |
| time per image, Chromium, CPU 4x slower | clean | one |
| first answer at 20 Mbit/s, Chromium and WebKit | clean | one of seven rounds each |
| first answer, Chromium, localhost | clean | one |
| first answer, WebKit, localhost | no clean rerun; not used | |
| memory, Chromium and WebKit | clean | one |

- Other sessions used the machine. "Clean" means that the recorded load stayed at 6 or below and that
  no heavy job was found beside the run.
- Several contenders' first-round load is much slower than their later ones, which accounts for most
  of the wide maxima.
- WebKit's warm paced load is slow for the largest engines, apparently because it fetched them again.

## Not checked

A real phone, Firefox, Safari itself, x86 or Linux, HTTPS, relaxed SIMD (not in the Blood build, and
not tried in the others), energy, integer-arithmetic int8 in tract or Blood, and any captcha that did
not come from this repo's generator.

## Run it again

[bench/README.md](../bench/README.md). Raw data is in `bench/results/`: the first runs at the top,
reruns under `later/`, disturbed ones marked in their names. `uv run python bench/report.py` prints
the tables below.

## Tables

### Size, kB, compressed offline (not timed)

| contender | engine raw | gzip | brotli | model raw | gzip | brotli | both, br |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blood | 29 | 13 | 11 | 3,259 | 3,027 | 2,991 | 3,002 |
| blood-int8 | 29 | 13 | 11 | 824 | 743 | 731 | 742 |
| tract | 16,705 | 4,663 | 2,654 | 3,265 | 3,029 | 2,993 | 5,647 |
| tract-small | 7,141 | 2,217 | 1,494 | 3,265 | 3,029 | 2,993 | 4,486 |
| tract-int8 | 16,705 | 4,663 | 2,654 | 833 | 745 | 733 | 3,387 |
| ort-reduced-1t | 1,375 | 508 | 391 | 3,285 | 3,035 | 2,997 | 3,387 |
| ort-reduced-1t-int8 | 1,375 | 508 | 391 | 871 | 754 | 739 | 1,130 |
| ort-reduced-4t | 1,375 | 508 | 391 | 3,285 | 3,035 | 2,997 | 3,387 |
| ort-1t | 14,927 | 3,819 | 2,473 | 3,265 | 3,029 | 2,993 | 5,465 |
| ort-1t-int8 | 14,927 | 3,819 | 2,473 | 833 | 745 | 733 | 3,206 |
| ort-1t-int8-compute | 14,927 | 3,819 | 2,473 | 864 | 752 | 738 | 3,211 |
| ort-4t | 14,927 | 3,819 | 2,473 | 3,265 | 3,029 | 2,993 | 5,465 |
| ort-webgpu | 28,872 | 7,143 | 4,352 | 3,265 | 3,029 | 2,993 | 7,344 |

### Navigation to first answer, ms: median (min-max)

| contender | chromium local cold (rerun) | chromium local warm (rerun) | chromium paced cold (rerun) | chromium paced warm (rerun) | webkit local cold (no clean run) | webkit local warm (no clean run) | webkit paced cold (rerun) | webkit paced warm (rerun) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blood | 58 (56-125) | 55 (55-57) | 1462 (1443-1465) | 73 (72-74) | - | - | 1593 (1590-1596) | 153 (151-153) |
| blood-int8 | 53 (32-59) | 49 (49-50) | 530 (514-533) | 55 (54-56) | - | - | 662 (657-670) | 150 (147-158) |
| tract | 129 (125-645) | 125 (124-126) | 2571 (2560-2573) | 143 (142-145) | - | - | 2680 (2674-2685) | 1331 (1328-1331) |
| tract-small | 107 (101-372) | 99 (99-104) | 2082 (2078-2108) | 118 (117-121) | - | - | 2210 (2199-2218) | 184 (182-192) |
| tract-int8 | 147 (141-152) | 141 (141-145) | 1689 (1686-1693) | 148 (146-154) | - | - | 1802 (1785-1806) | 1352 (1350-1353) |
| ort-reduced-1t | 74 (69-200) | 73 (68-75) | 1778 (1741-1783) | 93 (92-95) | - | - | 1898 (1891-1901) | 161 (160-169) |
| ort-reduced-1t-int8 | 69 (62-72) | 67 (65-68) | 838 (832-846) | 73 (70-76) | - | - | 968 (959-973) | 163 (161-167) |
| ort-reduced-4t | 67 (64-73) | 68 (63-71) | 1769 (1761-1771) | 89 (88-90) | - | - | 1889 (1884-1892) | 157 (156-160) |
| ort-1t | 152 (148-705) | 155 (153-156) | 2696 (2691-2708) | 174 (173-177) | - | - | 2788 (2784-2822) | 1268 (1265-1279) |
| ort-1t-int8 | 151 (147-155) | 148 (146-160) | 1770 (1752-1778) | 156 (154-173) | - | - | 1856 (1845-1867) | 1270 (1267-1272) |
| ort-1t-int8-compute | 157 (152-165) | 159 (155-161) | 1779 (1764-1788) | 164 (161-173) | - | - | 1874 (1840-1879) | 1278 (1276-1299) |
| ort-4t | 152 (144-158) | 150 (145-155) | 2689 (2681-2699) | 169 (164-171) | - | - | 2781 (2775-2787) | 1262 (1247-1267) |
| ort-webgpu | 272 (269-1434) | 262 (260-266) | 3565 (3556-3587) | 285 (281-290) | - | - | 3603 (3596-3614) | 2075 (2069-2078) |
| ort-reduced-1t-preload | - | - | 1625 (1619-1626) | 83 (82-84) | - | - | 1717 (1714-1724) | 159 (159-161) |
| ort-reduced-1t-int8-preload | - | - | 700 (693-702) | 66 (65-67) | - | - | 827 (820-835) | 160 (158-162) |
| ort-reduced-4t-preload | - | - | 1620 (1613-1624) | 80 (79-80) | - | - | 1712 (1705-1715) | 157 (155-162) |
| ort-1t-preload | - | - | 2521 (2517-2525) | 167 (166-176) | - | - | 2620 (2614-2622) | 1260 (1250-1277) |
| ort-1t-int8-preload | - | - | 1623 (1619-1624) | 152 (150-155) | - | - | 1719 (1705-1726) | 1260 (1238-1263) |
| ort-1t-int8-compute-preload | - | - | 1633 (1618-1636) | 160 (159-161) | - | - | 1729 (1726-1732) | 1270 (1264-1283) |
| ort-4t-preload | - | - | 2518 (2514-2519) | 164 (163-167) | - | - | 2617 (2613-2618) | 1256 (1252-1260) |
| ort-webgpu-preload | - | - | 3395 (3392-3402) | 281 (279-284) | - | - | 3438 (3433-3452) | 2069 (2063-2078) |

### Time per image, ms: median of each round's median (min-max of rounds)

| contender | Chromium (rerun) | WebKit (rerun) | Chromium, CPU 4x slower (rerun) |
| --- | ---: | ---: | ---: |
| blood | 11.4 (11.3-11.4) | 12 (12-12) | 45.9 (45.8-46.0) |
| blood-int8 | 11.4 (11.3-11.4) | 12 (12-12) | 45.9 (45.8-46.0) |
| tract | 9.6 (9.6-9.6) | 10 (10-11) | 40.3 (40.3-40.4) |
| tract-small | 11.3 (11.3-11.3) | 12 (12-13) | 47.5 (47.3-47.5) |
| tract-int8 | 9.6 (9.6-9.6) | 10 (10-11) | 40.1 (40.0-40.1) |
| ort-reduced-1t | 10.2 (10.1-10.2) | 11 (11-12) | 42.1 (42.0-42.1) |
| ort-reduced-1t-int8 | 10.4 (10.4-10.5) | 11 (11-12) | 43.0 (42.9-43.1) |
| ort-reduced-4t | 3.0 (3.0-3.0) | 3 (3-3) | - |
| ort-1t | 10.1 (10.0-10.1) | 11 (11-11) | 42.0 (41.9-42.3) |
| ort-1t-int8 | 10.2 (10.1-10.3) | 11 (11-11) | 42.5 (42.4-42.6) |
| ort-1t-int8-compute | 10.6 (10.6-10.6) | 11 (11-12) | 44.7 (44.5-44.8) |
| ort-4t | 3.0 (2.9-3.0) | 3 (3-3) | - |
| ort-webgpu | 1.9 (1.8-1.9) | 3 (3-9) | - |

### Peak resident memory above an empty page, MB: median (min-max)

| contender | Chromium page process (rerun) | Chromium all processes (rerun) | WebKit page process (rerun) | WebKit all processes (rerun) |
| --- | ---: | ---: | ---: | ---: |
| blood | 63 (63-63) | 91 (91-92) | 67 (65-78) | 74 (74-91) |
| blood-int8 | 48 (48-48) | 77 (77-79) | 55 (54-56) | 51 (51-52) |
| tract | 187 (183-188) | 218 (211-219) | 245 (244-245) | 272 (269-272) |
| tract-small | 145 (144-150) | 173 (173-178) | 165 (164-169) | 196 (194-196) |
| tract-int8 | 185 (185-187) | 215 (213-217) | 238 (236-239) | 258 (252-259) |
| ort-reduced-1t | 83 (83-84) | 111 (110-117) | 107 (105-107) | 117 (114-117) |
| ort-reduced-1t-int8 | 70 (69-70) | 98 (97-99) | 101 (100-102) | 101 (101-102) |
| ort-reduced-4t | 95 (95-96) | 127 (126-129) | 119 (117-120) | 128 (126-130) |
| ort-1t | 157 (157-157) | 186 (184-188) | 187 (187-188) | 208 (208-209) |
| ort-1t-int8 | 154 (154-156) | 185 (183-185) | 181 (181-182) | 193 (191-194) |
| ort-1t-int8-compute | 165 (164-165) | 196 (192-199) | 186 (184-187) | 198 (196-200) |
| ort-4t | 173 (171-174) | 201 (201-202) | 204 (203-205) | 226 (225-226) |
| ort-webgpu | 322 (293-324) | 371 (343-371) | 750 (635-852) | 809 (697-912) |

### Exact match with 95% bootstrap interval (not timed)

| contender | Chromium test | unseen font | WebKit test | unseen font |
| --- | ---: | ---: | ---: | ---: |
| blood | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) |
| blood-int8 | 99.8% (99.5%-100.0%) | 86.6% (83.4%-89.6%) | 99.8% (99.5%-100.0%) | 86.6% (83.4%-89.6%) |
| tract | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) |
| tract-small | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) |
| tract-int8 | 99.8% (99.5%-100.0%) | 86.6% (83.4%-89.6%) | 99.8% (99.5%-100.0%) | 86.6% (83.4%-89.6%) |
| ort-reduced-1t | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) |
| ort-reduced-1t-int8 | 99.8% (99.5%-100.0%) | 86.6% (83.4%-89.6%) | 99.8% (99.5%-100.0%) | 86.6% (83.4%-89.6%) |
| ort-reduced-4t | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) |
| ort-1t | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) |
| ort-1t-int8 | 99.8% (99.5%-100.0%) | 86.6% (83.4%-89.6%) | 99.8% (99.5%-100.0%) | 86.6% (83.4%-89.6%) |
| ort-1t-int8-compute | 99.8% (99.5%-100.0%) | 86.6% (83.4%-89.6%) | 99.8% (99.5%-100.0%) | 86.6% (83.4%-89.6%) |
| ort-4t | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) |
| ort-webgpu | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) | 99.8% (99.5%-100.0%) | 86.4% (83.2%-89.4%) |

## First runs

Kept as measured. The server sent gzip and compressed each file on its first request,
and ONNX Runtime fetched its files one after another.
Browser tests ran beside the first WebKit start-up run, whatever its label says.

### Navigation to first answer, ms: median (min-max)

| contender | chromium local cold (first run, disturbed) | chromium local warm (first run, disturbed) | chromium paced cold (first run, disturbed) | chromium paced warm (first run, disturbed) | webkit local cold (first run, clean) | webkit local warm (first run, clean) | webkit paced cold (first run, clean) | webkit paced warm (first run, clean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blood | 68 (58-127) | 58 (55-62) | 1448 (1443-1512) | 61 (57-61) | 166 (164-234) | 151 (150-155) | 1584 (1565-1651) | 151 (149-176) |
| blood-int8 | 58 (50-64) | 52 (51-56) | 526 (517-536) | 54 (53-55) | 164 (162-168) | 149 (145-156) | 657 (650-664) | 147 (147-149) |
| tract | 141 (129-650) | 130 (125-133) | 3385 (3368-3387) | 126 (125-130) | 215 (213-736) | 193 (192-194) | 3491 (3488-3494) | 2127 (2118-2148) |
| tract-small | 117 (106-368) | 104 (100-110) | 2382 (2366-2385) | 100 (100-111) | 204 (201-484) | 182 (180-185) | 2494 (2476-2792) | 181 (180-197) |
| tract-int8 | 154 (149-159) | 146 (141-149) | 2496 (2477-2500) | 143 (141-150) | 228 (227-241) | 216 (213-222) | 2601 (2596-2602) | 2148 (2143-2149) |
| ort-reduced-1t | 82 (73-205) | 77 (75-77) | 1803 (1777-1981) | 77 (76-77) | 178 (176-307) | 159 (157-161) | 1930 (1921-2098) | 160 (158-177) |
| ort-reduced-1t-int8 | 73 (64-78) | 69 (67-69) | 889 (859-892) | 70 (69-74) | 179 (176-186) | 160 (158-162) | 1015 (1010-1030) | 161 (159-163) |
| ort-reduced-4t | 74 (63-134) | 70 (68-71) | 1801 (1774-1812) | 72 (71-83) | 173 (172-175) | 156 (154-159) | 1923 (1917-1929) | 156 (153-160) |
| ort-1t | 167 (160-690) | 162 (161-173) | 3214 (3196-3812) | 168 (154-176) | 228 (222-770) | 212 (210-217) | 3304 (3294-3878) | 1795 (1780-1796) |
| ort-1t-int8 | 175 (147-246) | 155 (148-165) | 2296 (2284-2310) | 149 (146-153) | 229 (224-236) | 214 (212-217) | 2385 (2383-2398) | 1800 (1790-1803) |
| ort-1t-int8-compute | 168 (155-185) | 165 (158-166) | 2306 (2291-2332) | 157 (156-172) | 237 (234-242) | 221 (220-225) | 2394 (2389-2421) | 1794 (1783-1809) |
| ort-4t | 161 (152-200) | 156 (154-157) | 3208 (3196-3220) | 151 (147-172) | 222 (219-224) | 206 (204-208) | 3302 (3290-3306) | 1788 (1783-1794) |
| ort-webgpu | 287 (265-1531) | 273 (267-289) | 4662 (4659-5837) | 266 (264-291) | 283 (279-1434) | 267 (264-271) | 4697 (4686-5842) | 3176 (3156-3183) |

### Time per image, ms: median of each round's median (min-max of rounds)

| contender | Chromium (first run, clean) | WebKit (first run, disturbed) | Chromium, CPU 4x slower (first run, clean) |
| --- | ---: | ---: | ---: |
| blood | 11.4 (11.3-11.4) | 12 (12-12) | 46.0 (45.9-46.2) |
| blood-int8 | 11.4 (11.3-11.4) | 12 (12-12) | 46.2 (45.9-46.8) |
| tract | 9.6 (9.6-9.6) | 10 (10-10) | 40.4 (40.2-40.5) |
| tract-small | 11.3 (11.2-11.3) | 12 (12-12) | 47.5 (47.4-48.3) |
| tract-int8 | 9.5 (9.5-9.7) | 10 (10-10) | 40.1 (40.0-40.2) |
| ort-reduced-1t | 10.2 (10.1-10.2) | 11 (11-11) | 42.1 (42.1-42.2) |
| ort-reduced-1t-int8 | 10.4 (10.4-10.5) | 11 (11-11) | 43.2 (43.0-43.3) |
| ort-reduced-4t | 3.0 (2.9-3.0) | 3 (3-3) | - |
| ort-1t | 10.1 (10.0-10.2) | 11 (10-11) | 42.3 (42.1-42.5) |
| ort-1t-int8 | 10.2 (10.1-10.3) | 11 (11-11) | 42.6 (42.5-42.7) |
| ort-1t-int8-compute | 10.6 (10.6-10.6) | 11 (11-11) | 44.7 (44.7-45.0) |
| ort-4t | 3.0 (2.9-3.0) | 3 (3-3) | - |
| ort-webgpu | 1.8 (1.8-1.9) | 3 (3-3) | - |

### Peak resident memory above an empty page, MB: median (min-max)

| contender | Chromium page process (first run, disturbed) | Chromium all processes (first run, disturbed) | WebKit page process (first run, disturbed) | WebKit all processes (first run, disturbed) |
| --- | ---: | ---: | ---: | ---: |
| blood | 64 (63-64) | 90 (89-92) | 66 (65-78) | 75 (74-92) |
| blood-int8 | 48 (48-48) | 76 (76-79) | 55 (55-56) | 53 (52-54) |
| tract | 186 (186-189) | 216 (214-217) | 244 (243-245) | 274 (270-275) |
| tract-small | 145 (143-146) | 176 (170-178) | 165 (163-167) | 195 (193-196) |
| tract-int8 | 188 (185-189) | 217 (212-220) | 238 (238-239) | 260 (259-260) |
| ort-reduced-1t | 84 (83-84) | 111 (109-112) | 106 (105-106) | 117 (115-117) |
| ort-reduced-1t-int8 | 70 (70-70) | 97 (96-98) | 100 (99-100) | 101 (100-102) |
| ort-reduced-4t | 96 (93-96) | 126 (121-126) | 119 (118-120) | 129 (128-131) |
| ort-1t | 158 (158-159) | 186 (186-188) | 187 (186-189) | 209 (208-212) |
| ort-1t-int8 | 155 (155-156) | 185 (183-186) | 182 (182-183) | 195 (195-197) |
| ort-1t-int8-compute | 165 (165-166) | 194 (192-198) | 185 (185-186) | 199 (197-202) |
| ort-4t | 173 (173-173) | 201 (201-205) | 203 (202-206) | 226 (224-229) |
| ort-webgpu | 290 (288-324) | 340 (338-369) | 701 (652-745) | 764 (709-808) |
