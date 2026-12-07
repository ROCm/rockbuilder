Rockbuilder TorchCodec nightly patch integration

Rockbuilder selects this directory automatically from APP_NAME=torchcodec and
APP_VERSION=main in apps/torchcodec_nightly.cfg and applies *.patch with git am
in filename order during source checkout. This mail-formatted copy preserves
all source hunks of the res_1 raw diff byte-for-byte after mail extraction.
No prototype commits or source checkouts were modified to produce this file.

Application validated on nightly 5d9dc35 using an isolated Git index, including
added files. No build on this newer revision was performed. Implementation and
benchmark validation used upstream 31c3b0b. The res_1 archive remains unchanged.

Both backends default OFF. Enabling requires ENABLE_VAAPI=ON, or
ENABLE_VAAPI_HIP=ON (also enables VAAPI), with ENABLE_CUDA=0 for HIP.
The existing nightly build configuration is unchanged. See tools/vaapi/README.md
added by the patch for dependencies, flags and usage. The tested build wrapper
is archived under torchcodec_tests/res_1/build/.

Original archived documentation follows. Raw-diff instructions below refer to
the res_1 archive, not this mail-formatted Rockbuilder copy.

TorchCodec source changes used for res_1

Upstream repository:https://github.com/pytorch/torchcodec.git
Exact base commit:31c3b0bd65d4950eb6df854b77ecf944cf873f8b
Patch order:series contains one cumulative patch.

0001-add-vaapi-hip-and-odd-dimension-support.patch

This is a complete git diff against the upstream base, not a git-format-patch
commit series. It captures all19 staged/uncommitted files used by this prototype.
Apply once with git apply, not git am. No commits were created for this snapshot.

Implemented changes
1. ENABLE_VAAPI and device_variant="vaapi": FFmpeg VAAPI hardware decoding with
   an explicit DRM render node, hardware-frame download, lossless NV12->YUV420P
   layout normalization, existing CPU colour conversion/transforms, and optional
   RGB tensor copy to a ROCm GPU. No silent software-decoding fallback.
2. ENABLE_VAAPI_HIP and device_variant="vaapi_hip": linear VAAPI surfaces exported
   as DRM PRIME/DMA-BUF objects, cached HIP external-memory imports, same-physical-
   GPU validation, plane/modifier/bounds validation, and HIP colour conversion
   directly into a PyTorch tensor on its current stream. Includes synchronization,
   surface-pool lifetime management, resource cleanup and public backend selection.
3. Shared colour-matrix code extracted from CUDA-only helpers; existing kernels
   compile through HIP. Safe scalar handling covers partial blocks and odd row strides.
4. Odd-height HIP chroma interpolation matches FFmpeg's geometry-dependent scaler:
   vertical bicubic chroma, plus horizontal interpolation when width is also odd.
   Sparse coefficient tables are generated once per resolution with public swscale
   on synthetic basis signals, then cached on GPU. Actual decoded pixels stay on
   GPU. Coefficient precision, boundary behavior and RGB quantization are preserved.
5. CMake/environment toggles, required HIP/libva headers, integration tests,
   benchmark/probe tools and design/build documentation accompany the implementation.

The optimized backend in this snapshot supports NV12,uint8 output without resizing
or transforms. P010/HDR and other output dtypes use the staged path where supported.
Top/left cropping is rejected. Hardware codec size limits apply. Odd widths/heights
are supported and tested. The CPU reference colour tolerance remains two uint8
levels, unchanged; no tolerance relaxation was used to pass the new cases.
NVIDIA CUDA compilation was not available for validation. Tested hardware:gfx1100/gfx90a.

Apply to a separate checkout at the base commit:
  git -C /path/to/torchcodec apply --check \
    /home/butler/rcb_ai_wsp_torchcodec/torchcodec_tests/res_1/patches/0001-add-vaapi-hip-and-odd-dimension-support.patch
  git -C /path/to/torchcodec apply \
    /home/butler/rcb_ai_wsp_torchcodec/torchcodec_tests/res_1/patches/0001-add-vaapi-hip-and-odd-dimension-support.patch

validation.txt records successful application against the exact upstream affected
files and byte-for-byte equality with all19 saved source files. The source overlay
and original tools/vaapi/README.md retain the full implementation/design rationale.
The build wrapper under../build/ records the exact original SDK/build flags; its
checkout/venv paths must be adapted when building a different checkout.

These are the TorchCodec changes used for this version. Earlier TheRock,FlyDSL
and torchvision build-environment fixes are separate infrastructure changes,
not extra patches to apply on top of this TorchCodec source tree.


Second patch: 0002-add-antialiased-hip-resizing.patch

Adds GPU antialiased bilinear Resize through the public decoder transform API.
The shared plane primitive supports luma, UV and RGB with byte pitches; the
current decoder uses full-resolution GPU RGB conversion followed by GPU resize.
54 new resize integration cases per GPU and 36 independent plane cases pass.
Cropping, rotation, automatic aspect-ratio policies and encoding remain pending.
The full two-patch series applies to nightly 5d9dc35; runtime tests used 31c3b0b.
See torchcodec_tests/res_2/ for reproducible results and the tested wheel.


Third patch: 0003-add-direct-hip-vaapi-encoding.patch

Adds direct GPU RGB-to-NV12 plus VAAPI encoding through explicit codec names
in the existing VideoEncoder/streaming Encoder API. H264/HEVC validated on both
GPUs, AV1 on gfx1100. Pixel data stays on GPU; compressed bytes are CPU output.
Includes safe empty-session handling and explicit HEVC/AV1 dimension restrictions
for the reproduced installed-stack display-cropping problem, not a proven kernel bug.
275 GPU integration cases and 10 selected CPU cases pass; one unsupported AV1
case is skipped on gfx90a. Results, tested wheel and reproductions: torchcodec_tests/res_3/.
All three patches apply to nightly 5d9dc35; runtime tests use base 31c3b0b.


Fourth patch: 0004-add-direct-gpu-transcoding.patch

Adds encoders.transcode_video for a selected progressive SDR video stream.
Shares decoder VA display/frame references for unchanged geometry; optional HIP
resize operates directly on Y/UV planes into an encoder pool on the same display.
No RGB roundtrip or host pixel staging. Sharing context references does not copy
pixels; VA surface IDs are local to a display context. Synchronization remains.
Preserves colour tags and timestamp intervals, including VFR gaps, while rebasing
PTS to zero. Explicit audio drop, exclusive destination creation, flush/drain and
resource cleanup are checked. Existing format and encoder size limits remain.
173 GPU0 cases, 172 GPU1 cases and 10 selected CPU cases pass, with one unsupported
AV1 skip. Exact results, whole-pipeline benchmarks and tested wheel: res_4.
All four mail patches apply together on nightly 5d9dc35; runtime uses 31c3b0b.


Fifth patch: 0005-add-p010-and-explicit-hdr-operations.patch

Adds P010 DMA-BUF/HIP import, normalized float32 RGB decode, 16-bit plane resize,
and direct 10-bit HEVC/SDR AV1 transcode. Preserves PQ/HLG and static HDR10 metadata
for HEVC. Rejects unsupported dynamic HDR rather than silently losing metadata.
Adds explicit transforms.hdr_to_linear and hdr_to_sdr tensor operations; these
require transfer/primaries/peak choices and never run automatically in decoding.
The documented tone mapper uses extended Reinhard luminance mapping and gamut
clipping into BT709. Bounded coded RGB only; no production headroom or negative
values. Standalone tensor encoding remains uint8/NV12 at this checkpoint.

Runtime validation: 218 GPU0 cases, 216 GPU1 cases with two unsupported AV1 skips,
10 CPU regressions, 58 HDR tensor cases and 72 independent native plane cases pass.
72 new decode-to-float32 measurements are retained under torchcodec_formats_dev/work,
with logs, input hashes, commands and independent reference tests. res_1 through
res_4 remain sealed and unchanged. This checkpoint is not a sealed res_5 archive.
All five patches reproduce current tested source byte-for-byte on base 31c3b0b.
Native builds cover six FFmpeg variants; runtime validation uses FFmpeg 6.1.1.
Enable ENABLE_VAAPI=ON and ENABLE_VAAPI_HIP=ON to build these optional backends;
this checkout's default nightly configuration does not enable them automatically.


Sixth patch: 0006-add-high-precision-p010-tensor-encoding.patch

Adds explicit normalized float32 coded RGB -> P010 HEVC/AV1 tensor encoding in
both VideoEncoder and streaming Encoder. The shared RGB->YUV kernel retains
uint8/NV12 defaults, quantizes P010 once, and averages 2x2 chroma before rounding.
Requires finite [0,1] float32, matching device/dimensions and explicit p010le.
Range/matrix choices are validated; PQ/HLG tags describe already-coded inputs.
No automatic transfer conversion, mastering metadata generation or CPU pixel copy.
Only a four-byte validity flag is read at the existing stream-completion boundary.
Scalar pair-store fallback handles sample-aligned offsets/pitches safely.

Current full regression: 307 GPU0 cases, 304 GPU1 cases with three unsupported AV1
skips and 10 CPU regressions pass. Four extra odd-dimension/resource cases pass per
GPU. Final packaged wheel passes all 35 focused cases on W7900 and 34 with one AV1
skip on MI210, plus 144 native kernel/storage/canary cases across both GPUs.
126 new timings cover encoding and explicit HDR tensor operations. Encoder timing
includes open, GPU conversion, submission, compressed output and flush; preallocated
input and no file IO. Results at 720p, 1440p and 4K; 1080p remains rejected by the
existing HEVC/AV1 alignment guard. Equal qp does not imply equal 8/10-bit quality.

All six patches apply on tested 31c3b0b and newer nightly 5d9dc35. The tested base
application reproduces source byte-for-byte. Newer nightly runtime remains untested.
See torchcodec_tests/res_5 for the immutable format-stage results, wheel, inputs,
patches, hashes, test sources, reproduction scripts and stated limitations.
Backends remain optional and OFF in this checkout's unmodified nightly config.


Seventh patch: 0007-add-hip-decoder-crops-and-rotation.patch

Adds ordered CenterCrop, RandomCrop and explicit Crop(size, top=..., left=...)
to the direct GPU decoder, plus metadata rotation before user transforms. Reuses
the existing GPU tensor rotation helper and exact GPU rectangle copies. NV12/P010,
uint8/float32, odd coordinates/dimensions, batches and current streams supported.
Center origins match existing FFmpeg nearest-even rounding; no padding is added.

63 new geometry cases pass on each GPU; full regressions pass 374 GPU0 cases
(one initially missing fixture passes separately) and 371 GPU1 cases/3 AV1 skips.
50 upstream CPU transform cases pass. 72 geometry timing records retain raw data,
commands and median/min/max in torchcodec_transforms_dev/work. The tested wheel is
isolated there; res_1 through res_5 remain sealed and unchanged. No res_6 sealed yet.
All seven patches apply on 31c3b0b and 5d9dc35; runtime validation uses 31c3b0b.
Aspect-ratio policies, non-square pixels, explicit rotation API and geometry in the
direct YUV transcoder remain pending. Full RGB conversion precedes geometry; no
fused ROI conversion or zero-copy-crop performance claim is made.


Eighth patch: 0008-add-aspect-resizing-and-pixel-shape-handling.patch

Adds ResizeAspect fit/letterbox and fill/crop policies with automatic or explicit
pixel shape, plus explicit right-angle Rotate. Corrects header SAR resolution via
FFmpeg, including container metadata missing from codecpar. Rotations invert SAR;
crop preserves it; resize defines square pixels. Reusable transform objects are
not mutated. Black padding is GPU RGB, preserving uint8/high-precision staging.
62 new decoder geometry/metadata cases per GPU configuration and 59 upstream CPU
transform/metadata cases pass in the complete series. No implicit HDR conversion.


Ninth patch: 0009-add-direct-yuv-transcode-geometry.patch

Adds the geometry list to direct Y/UV transcoding, with no RGB roundtrip or host
pixel staging. Handles odd intermediates and chroma phase, full/limited black,
source pixel-shape preservation, square-pixel aspect correction and burned-in
metadata/user rotation. Retains display-context sharing, surface forwarding,
legacy separable resize, timestamps, colour/HDR data and safe file/FD cleanup.
processed_frames aliases resized_frames for all processed geometry frames.

Combined full and targeted validation: 472 cases pass with GPU0 selected; 468 pass
with GPU1 selected and four unsupported AV1 skips. 59 CPU cases and 216 native
plane/filter/storage/canary cases pass. 216 new timing records include full file
transcode and steady decode geometry, plus the earlier 72 crop measurements.
New general geometry is slower than preserved legacy resize; no speedup claim.
Results, exact inputs/outputs, tested wheel, sources, commands and hashes: res_6.
All nine patches apply on 31c3b0b and 5d9dc35 and reproduce the tested base source
byte-for-byte. Newer nightly runtime remains untested. HEVC/AV1 alignment guards
remain; this does not fix the installed-stack 1080p display-cropping limitation.
This checkout's default nightly config still leaves VAAPI/HIP disabled; enable
both backends and the matching HIP architecture flags as in the saved build script.


0010-add-audio-and-stream-handling-to-gpu-transcoding.patch
  Add explicit audio copy/encode, subtitle copy, selected attachments and
  descriptive container/stream/chapter metadata preservation to direct GPU
  transcoding. One common rational timeline retains relative starts and codec
  preroll; automatic muxer timestamp shifts are disabled to keep chapters aligned.
  Compressed packet copying does not decode audio. Audio re-encoding uses CPU
  decode/resampling/FIFO/encoding while video stays in the VAAPI/HIP YUV path.
  Expose codec/rate/channels/bitrate and absolute stream selections, with bounded
  leading compressed buffering. Preserve compatible sample formats and FLAC
  integer precision through24bits; require canonical channel layouts (infer only
  unspecified mono/stereo), continuous timestamps and fixed audio formats.
  Reject incompatible containers, missing timing, internal gaps/overlaps and
  ambiguous surround layout. No implicit shortest trim, cover-art/extra-video
  copy, subtitle conversion, or automatic gap filling. Metadata remains dependent
  on container capabilities. Keep all prior HEVC/AV1 dimension/HDR restrictions.
  All ten patches apply on tested31c3b0b and nightly5d9dc35. Runtime uses31c3b0b,
  FFmpeg6.1.1 and matching rebuilt torch; newer nightly was not built/tested.
  New37 audio/stream tests pass on each GPU (W7900/gfx1100, MI210/gfx90a).
  Prior regressions:472 GPU0 pass;468 GPU1 pass/4 unsupported AV1 skips;
  59 CPU transform/metadata and13 CPU audio/mux encoder tests pass.
  Exact tested tree673064475306c4211b27f23e483d19ecd3c2cfbb. res_7 records wheel,
  input/output media, commands, logs, patches and a small720p stream-policy
  benchmark; it is not the res_1/res_4 full regression throughput matrix.
  See tools/vaapi/README.md and work/build_streams.sh in the saved sources/results.
  Patches are integrated here; nightly config still defaults VAAPI/HIP OFF.

0012-optimize-separable-yuv-reductions.patch
  Use separable float triangle filtering for substantial axis-aligned YUV
  reductions, preserving sample coordinates/chroma phases and quantizing once.
  Gate small/weak cases; retain the direct sampler for other geometry/borders.
  Adds bounded scratch, no extra synchronization or CPU pixel staging.
  At most one-code floating-point differences; nine CPU-reference GPU cases.
  Full518 W7900/514 MI210 pass,4 unsupported AV1 skips;59 CPU pass.
  Native kernel work is faster;160 paired end-to-end timings average only+0.20%.
  No general application FPS gain claimed. Reproductions/results: res_10.
  Number0011 remains reserved for the separate asynchronous experiment and is
  intentionally absent from users/lamikr/torchcodec_amdgpu. No worker added here.

0013-preserve-hevc-visible-dimensions.patch
  Support even HEVC visible sizes, including1920x1080, through explicit64x16
  GPU edge padding and FFmpeg hevc_metadata conformance windows in both extradata
  and packets. Visible pixels are not stretched. NV12/P010 tensor encoding and
  direct transcoding use the same visible/coded distinction. Nonaligned direct
  forwarding adds a GPU plane copy; there is no host pixel transfer or RGB pass.
  Aligned HEVC/H264 paths remain unchanged; AV1 still requires64x16 alignment.
  The upstream Mesa HEVC cropping fix is included in Mesa26.2.0; AV1 is separate.
  Tests and benchmarks use the installed Mesa25.2.8/FFmpeg6.1.1 stack. Preserve
  exact reproduction, baseline/current wheels, inputs and outputs in res_11.
  Patch0011 remains experimental and excluded. No nightly runtime validation.

0014-honor-hevc-encoder-surface-minimums.patch
  Query HEVC Main/Main10 minimum coded dimensions from the active VAAPI
  display. Extend the existing GPU padding/conformance crop for small visible
  sizes below driver minima (gfx1201 requires coded width 384). NV12/P010
  tensor encoding and direct transcoding retain their visible dimensions.
  AV1 alignment guard remains unchanged. GPU small-size regression passes.

0015-make-amd-video-tests-portable.patch
  Match input/output raw-video colour tags to avoid FFmpeg reference conversion.
  Skip x265-generated 10-bit fixtures when the CLI is 8-bit-only; include a
  repository Main10 HDR reference independent of that CLI capability.
  Use valid AV1 sizes and GPU architecture checks rather than fixed ordinals.
  Full gfx1201 isolated validation: 523 passed, 19 explicit skips, 22 iGPU
  deselected. 80 repeated encode sessions keep FD count fixed at 8.
  FD cleanup requires independent upstream FFmpeg 7.1.5 backports under
  changes/patches/ffmpeg/7.1/ffmpeg/base; 0014/0015 do not fix FFmpeg itself.
  Evidence and exact patch snapshots: torchcodec_tests/res_nicki_2.
  Installed distro/SDK/.venv are unchanged; this is isolated validation.
