#include <cstdlib>
#include <cstdint>
#include <memory>
#include <vector>
#include <atomic>
#include <chrono>

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/frame_listener_impl.h>
#include <libfreenect2/registration.h>
#include <libfreenect2/packet_pipeline.h>

extern "C" {

// Bitmask flags
// 1 = color, 2 = depth (IR not yet implemented)

typedef void* K2Handle;

K2Handle k2_open(int flags);
void k2_close(K2Handle handle);
int k2_get_color(K2Handle handle, uint8_t** data, int* width, int* height);
int k2_get_depth_u8(K2Handle handle, uint8_t** data, int* width, int* height, float min_m, float max_m);
void k2_free(void* p);

}

struct K2Context {
  libfreenect2::Freenect2 fn2;
  libfreenect2::PacketPipeline* pipeline = nullptr;
  libfreenect2::Freenect2Device* dev = nullptr;
  std::unique_ptr<libfreenect2::SyncMultiFrameListener> listener;
  int flags = 0;

  K2Context(int f) : flags(f) {}
};

extern "C" K2Handle k2_open(int flags) {
  auto ctx = new K2Context(flags);

  // Use CPU pipeline for portability and stability on macOS
  ctx->pipeline = new libfreenect2::CpuPacketPipeline();

  if (ctx->fn2.enumerateDevices() <= 0) {
    delete ctx;
    return nullptr;
  }

  std::string serial = ctx->fn2.getDefaultDeviceSerialNumber();
  ctx->dev = ctx->fn2.openDevice(serial, ctx->pipeline);
  if (!ctx->dev) {
    delete ctx;
    return nullptr;
  }

  int types = 0;
  if (flags & 1) types |= libfreenect2::Frame::Color;
  if (flags & 2) types |= libfreenect2::Frame::Depth;
  // IR omitted for now

  ctx->listener.reset(new libfreenect2::SyncMultiFrameListener(types));
  if (flags & 1) ctx->dev->setColorFrameListener(ctx->listener.get());
  if (flags & 2) ctx->dev->setIrAndDepthFrameListener(ctx->listener.get());

  if (!ctx->dev->start()) {
    delete ctx;
    return nullptr;
  }
  return (K2Handle)ctx;
}

extern "C" void k2_close(K2Handle handle) {
  if (!handle) return;
  K2Context* ctx = (K2Context*)handle;
  if (ctx->dev) {
    ctx->dev->stop();
    ctx->dev->close();
  }
  if (ctx->pipeline) { delete ctx->pipeline; }
  delete ctx;
}

extern "C" void k2_free(void* p) {
  if (p) std::free(p);
}

extern "C" int k2_get_color(K2Handle handle, uint8_t** data, int* width, int* height) {
  if (!handle || !data || !width || !height) return 0;
  K2Context* ctx = (K2Context*)handle;
  if (!(ctx->flags & 1)) return 0;

  libfreenect2::FrameMap frames;
  if (!ctx->listener->waitForNewFrame(frames, 1000)) return 0;
  auto* cf = frames[libfreenect2::Frame::Color];
  if (!cf) { ctx->listener->release(frames); return 0; }

  const int w = (int)cf->width;
  const int h = (int)cf->height;
  // Color frame is 32-bit RGBX or BGRX. libfreenect2 uses BGRA default ordering in memory.
  const uint8_t* src = (const uint8_t*)cf->data;
  const int src_stride = (int)(cf->width * cf->bytes_per_pixel);
  uint8_t* out = (uint8_t*)std::malloc(w * h * 3);
  if (!out) { ctx->listener->release(frames); return 0; }

  // Convert BGRX -> RGB
  for (int y = 0; y < h; ++y) {
    const uint8_t* row = src + y * src_stride;
    uint8_t* dst = out + y * (w * 3);
    for (int x = 0; x < w; ++x) {
      const uint8_t b = row[x * 4 + 0];
      const uint8_t g = row[x * 4 + 1];
      const uint8_t r = row[x * 4 + 2];
      dst[x * 3 + 0] = r;
      dst[x * 3 + 1] = g;
      dst[x * 3 + 2] = b;
    }
  }

  *data = out;
  *width = w;
  *height = h;
  ctx->listener->release(frames);
  return 1;
}

extern "C" int k2_get_depth_u8(K2Handle handle, uint8_t** data, int* width, int* height, float min_m, float max_m) {
  if (!handle || !data || !width || !height) return 0;
  K2Context* ctx = (K2Context*)handle;
  if (!(ctx->flags & 2)) return 0;

  libfreenect2::FrameMap frames;
  if (!ctx->listener->waitForNewFrame(frames, 1000)) return 0;
  auto* df = frames[libfreenect2::Frame::Depth];
  if (!df) { ctx->listener->release(frames); return 0; }

  const int w = (int)df->width;
  const int h = (int)df->height;
  const float* src = (const float*)df->data; // depth in mm as float
  uint8_t* out = (uint8_t*)std::malloc(w * h);
  if (!out) { ctx->listener->release(frames); return 0; }

  const float min_mm = min_m * 1000.0f;
  const float max_mm = max_m * 1000.0f;
  const float range = (max_mm - min_mm) > 1e-3f ? (max_mm - min_mm) : 1.0f;

  for (int i = 0; i < w * h; ++i) {
    float d = src[i];
    // Map: near (min) -> 255 (white), far (max) -> 0 (black). Invalid/0 -> 0.
    uint8_t v = 0;
    if (d > 0.0f) {
      float t = 1.0f - ((d - min_mm) / range);
      if (t < 0.0f) t = 0.0f;
      if (t > 1.0f) t = 1.0f;
      v = (uint8_t)(t * 255.0f + 0.5f);
    }
    out[i] = v;
  }

  *data = out;
  *width = w;
  *height = h;
  ctx->listener->release(frames);
  return 1;
}
