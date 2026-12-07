FFmpeg 7.1.x VAAPI cleanup backports

Apply both base patches together. The first releases retained reconstruction
pictures; the second makes list traversal safe after each picture is freed.
Original upstream authors, messages and trailers are preserved unchanged.
Both apply to FFmpeg n7.1.5 and reproduce the isolated tested source exactly.
The combined fix is already in upstream FFmpeg n8.0.

This directory does not change the installed distro FFmpeg or activate a new
Rockbuilder application. Existing TorchCodec config still discovers the
runtime provided by the environment. The optional isolated validation runtime
is under work/torchcodec-gfx1201-fixes/ffmpeg-fixed and is not a complete distro
FFmpeg replacement: it has native codecs and dav1d but omits distro external
codec plugins. System CLI fixture generation remains separate.
