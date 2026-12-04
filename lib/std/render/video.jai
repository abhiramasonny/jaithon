#: Video recording and inspection: `VideoWriter` encodes render targets or RGBA pixels to .mp4 or .mov
#: (VideoToolbox on macOS, an `ffmpeg` pipe elsewhere), and helpers dump or tile frames as PNGs.
from std.gpu.launch import GPU, U32, array
from std.io import Path, write_bytes
from std.render.image import encode_rgba

fn _codec_id(codec: str) -> int {
    let name = codec.lower()
    if name == "hevc" or name == "h265" { return 0 }
    if name == "h264" or name == "avc" { return 1 }
    throw ValueError(f"VideoWriter: unknown codec '{codec}', expected 'hevc' or 'h264'")
}

#: Writes frames to a video file. Odd sizes are padded to even by repeating the last row and column.
#:
#: ```
#: let video = VideoWriter("out.mp4", 1280, 720, fps: 30, codec: "hevc")
#: video.write(target)    # an offscreen Target after Renderer.render, blitted on the GPU
#: video.write(pixels)    # packed RGBA8 array or bytes, width * height pixels
#: video.close()
#: ```
pub class VideoWriter {
    pub let path: str
    pub let width: int
    pub let height: int
    pub let fps: float
    pub var frames: int
    var _handle: int
    var _closed: bool

    #: Open `path` (`.mp4`, or `.mov` for QuickTime) for `width` by `height` frames at `fps`. `codec` is
    #: "hevc" or "h264". `quality` is 0.0 to 1.0, or a bitrate in bits per second when above 1.0. Without
    #: VideoToolbox the frames are piped into `ffmpeg` at a constant rate, and `time` is ignored.
    pub fn init(
        self,
        path: str,
        width: int,
        height: int,
        fps: float = 30.0,
        codec: str = "hevc",
        quality: float = 0.7
    ) {
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.frames = 0
        self._closed = false
        let bitrate = if quality > 1.0 { int(quality) } else { 0 }
        self._handle = __prim__.video_open(path, width, height, fps, _codec_id(codec), if bitrate > 0 {
            0.0
        } else {
            quality
        }, bitrate)
    }

    #: Append a frame at `time` seconds (default: frame index over fps; times must increase). `frame` is
    #: an offscreen `Target` whose last rendered frame is encoded without a CPU copy, a `U32` array of
    #: packed RGBA8, or `bytes` of RGBA. Returns the frames written so far.
    pub fn write(self, frame: any, time: float? = null) -> int {
        if self._closed { throw RuntimeError("VideoWriter.write(): the writer is closed") }
        let t = time ?? -1.0
        if isinstance(frame, bytes) {
            self.frames = __prim__.video_write_pixels(
                self._handle,
                frame,
                self.width,
                self.height,
                t
            )
        } elif isinstance(frame, array) {
            self.frames = __prim__.video_write_pixels(
                self._handle,
                frame.raw(),
                self.width,
                self.height,
                t
            )
        } elif isinstance(frame, list) {
            self.frames = __prim__.video_write_pixels(
                self._handle,
                frame,
                self.width,
                self.height,
                t
            )
        } else {
            self.frames = __prim__.video_write_target(self._handle, frame.handle, t)
        }
        return self.frames
    }

    #: Finish the file. Returns the frame count; calling it again does nothing.
    pub fn close(self) -> int {
        if self._closed { return self.frames }
        self._closed = true
        return __prim__.video_close(self._handle)
    }
}

#: What `probe` reports about a video file.
pub class VideoInfo {
    pub let width: int
    pub let height: int
    pub let duration: float
    pub let fps: float

    #: Describe a video of `width` by `height` pixels lasting `duration` seconds at `fps`.
    pub fn init(self, width: int, height: int, duration: float, fps: float) {
        self.width = width
        self.height = height
        self.duration = duration
        self.fps = fps
    }
}

#: Size, duration in seconds and nominal frame rate of the first video track of `path`.
pub fn probe(path: str) -> VideoInfo {
    let v = __prim__.video_info(path)
    return VideoInfo(int(v[0]), int(v[1]), v[2], v[3])
}

fn _thumb_height(info: VideoInfo, width: int) -> int {
    return max(1, int(float(width) * info.height / info.width + 0.5))
}

#: The frame of `path` at `seconds` as packed RGBA8, scaled to `width` pixels wide (0 keeps the size):
#: `(pixels, width, height)`.
pub fn read_frame(path: str, seconds: float, width: int = 0) -> tuple[array[any], int, int] {
    let info = probe(path)
    let w = if width > 0 { width } else { info.width }
    let h = _thumb_height(info, w)
    let pixels = array(U32, w * h, device: GPU)
    __prim__.video_frame(path, seconds, w, h, pixels.raw(), w, 0, 0)
    return (pixels, w, h)
}

#: Write a PNG of `path` every `every_seconds` (starting at 0) into `out_dir` as `frame_0000.png`,
#: scaled to `width` pixels wide when it is above 0. Returns the paths.
pub fn extract_frames(
    path: str,
    out_dir: str,
    every_seconds: float = 1.0,
    width: int = 0
) -> list[str] {
    if not every_seconds > 0.0 {
        throw ValueError("extract_frames(): every_seconds must be positive")
    }
    let info = probe(path)
    Path(out_dir).mkdir(parents: true, exist_ok: true)
    var paths: list[str] = []
    var k = 0
    while k * every_seconds < info.duration {
        let (pixels, w, h) = read_frame(path, k * every_seconds, width)
        let file = f"{out_dir}/frame_{k:04d}.png"
        write_bytes(file, encode_rgba(pixels, w, h))
        paths.push(file)
        k += 1
    }
    return paths
}

#: Tile `count` frames of `path`, evenly spaced over its duration, into one PNG at `out_path` with
#: `columns` per row and `thumb_width` pixel wide thumbnails. Returns `out_path`.
pub fn contact_sheet(
    path: str,
    out_path: str,
    count: int = 12,
    columns: int = 4,
    thumb_width: int = 320,
    gap: int = 4
) -> str {
    let info = probe(path)
    let cols = min(columns, count)
    let rows = (count + cols - 1) // cols
    let th = _thumb_height(info, thumb_width)
    let sheet_w = cols * thumb_width + (cols + 1) * gap
    let sheet_h = rows * th + (rows + 1) * gap
    let sheet = array(U32, sheet_w * sheet_h, device: GPU)
    let raw = sheet.raw()
    for i in 0..count {
        let x = gap + i % cols * (thumb_width + gap)
        let y = gap + i // cols * (th + gap)
        __prim__.video_frame(path, info.duration * i / count, thumb_width, th, raw, sheet_w, x, y)
    }
    write_bytes(out_path, encode_rgba(sheet, sheet_w, sheet_h))
    return out_path
}
